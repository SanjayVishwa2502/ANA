package main

import (
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"regexp"
	"strings"
	"time"
)

var safeID = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$`)
var sha256Hex = regexp.MustCompile(`^[a-fA-F0-9]{64}$`)

// AuditRecord contains only identifiers, audit metadata, and a payload digest.
type AuditRecord struct {
	TxID          string `json:"tx_id"`
	ActorID       string `json:"actor_id"`
	PatientID     string `json:"patient_id"`
	EncounterID   string `json:"encounter_id,omitempty"`
	ActionType    string `json:"action_type"`
	TimestampUTC  string `json:"timestamp_utc"`
	PayloadSHA256 string `json:"payload_sha256"`
	Scope         string `json:"scope,omitempty"`
	ExpiryUTC     string `json:"expiry_utc,omitempty"`
}

type permission struct {
	ActorID   string `json:"actor_id"`
	PatientID string `json:"patient_id"`
	Scope     string `json:"scope"`
	ExpiryUTC string `json:"expiry_utc,omitempty"`
	Active    bool   `json:"active"`
}

// MockWorldState provides an in-memory adapter for local chaincode tests.
type MockWorldState struct {
	state  map[string][]byte
	Events [][]byte
}

func NewMockWorldState() *MockWorldState {
	return &MockWorldState{state: make(map[string][]byte)}
}

func (ws *MockWorldState) PutState(key string, value []byte) error {
	ws.state[key] = append([]byte(nil), value...)
	return nil
}

func (ws *MockWorldState) GetState(key string) ([]byte, error) {
	value, exists := ws.state[key]
	if !exists {
		return nil, fmt.Errorf("key %s not found on ledger", key)
	}
	return append([]byte(nil), value...), nil
}

func (ws *MockWorldState) emit(record *AuditRecord) error {
	encoded, err := json.Marshal(record)
	if err != nil {
		return fmt.Errorf("serialize audit event: %w", err)
	}
	ws.Events = append(ws.Events, encoded)
	return nil
}

func validateID(value, field string, allowEmpty bool) error {
	if value == "" && allowEmpty {
		return nil
	}
	if !safeID.MatchString(value) {
		return fmt.Errorf("%s must be a non-empty identifier", field)
	}
	return nil
}

func permissionKey(actorID, patientID string) string {
	return "permission:" + actorID + ":" + patientID
}

func hashCanonical(value interface{}) (string, error) {
	encoded, err := json.Marshal(value)
	if err != nil {
		return "", err
	}
	digest := sha256.Sum256(encoded)
	return hex.EncodeToString(digest[:]), nil
}

func newTxID(prefix string) (string, error) {
	random := make([]byte, 16)
	if _, err := rand.Read(random); err != nil {
		return "", fmt.Errorf("generate transaction ID: %w", err)
	}
	return prefix + "_" + hex.EncodeToString(random), nil
}

// LogEvent commits only validated cryptographic metadata; payload text is never accepted.
func LogEvent(
	ws *MockWorldState,
	txID, actorID, patientID, encounterID, actionType, timestampUTC, payloadSHA256 string,
) (*AuditRecord, error) {
	for _, field := range []struct {
		value string
		name  string
		empty bool
	}{
		{txID, "tx_id", false},
		{actorID, "actor_id", false},
		{patientID, "patient_id", false},
		{encounterID, "encounter_id", true},
		{actionType, "action_type", false},
	} {
		if err := validateID(field.value, field.name, field.empty); err != nil {
			return nil, err
		}
	}
	if !sha256Hex.MatchString(payloadSHA256) {
		return nil, fmt.Errorf("payload_sha256 must be a 64-character hexadecimal digest")
	}
	if timestampUTC == "" {
		timestampUTC = time.Now().UTC().Format(time.RFC3339Nano)
	} else {
		timestamp, err := time.Parse(time.RFC3339Nano, timestampUTC)
		if err != nil {
			return nil, fmt.Errorf("timestamp_utc must be RFC3339: %w", err)
		}
		timestampUTC = timestamp.UTC().Format(time.RFC3339Nano)
	}
	if _, err := ws.GetState("event:" + txID); err == nil {
		return nil, fmt.Errorf("transaction %s is already finalized", txID)
	}
	record := &AuditRecord{
		TxID: txID, ActorID: actorID, PatientID: patientID,
		EncounterID: encounterID, ActionType: actionType,
		TimestampUTC: timestampUTC, PayloadSHA256: strings.ToLower(payloadSHA256),
	}
	encoded, err := json.Marshal(record)
	if err != nil {
		return nil, fmt.Errorf("serialize audit record: %w", err)
	}
	if err := ws.PutState("event:"+txID, encoded); err != nil {
		return nil, fmt.Errorf("write audit record: %w", err)
	}
	if err := ws.emit(record); err != nil {
		return nil, fmt.Errorf("emit audit event: %w", err)
	}
	return record, nil
}

// GrantAccess stores the active assignment and emits an immutable ACCESS_GRANTED event.
func GrantAccess(
	ws *MockWorldState, actorID, patientID, scope, expiryUTC string,
) (*AuditRecord, error) {
	if err := validateID(actorID, "actor_id", false); err != nil {
		return nil, err
	}
	if err := validateID(patientID, "patient_id", false); err != nil {
		return nil, err
	}
	scope = strings.ToUpper(scope)
	if scope != "READ" && scope != "WRITE" && scope != "READ_WRITE" {
		return nil, fmt.Errorf("scope must be READ, WRITE, or READ_WRITE")
	}
	if expiryUTC != "" {
		expiry, err := time.Parse(time.RFC3339Nano, expiryUTC)
		if err != nil || expiry.Location() == time.Local && !strings.ContainsAny(expiryUTC, "Z+-") {
			return nil, fmt.Errorf("expiry_utc must be an RFC3339 timestamp with timezone")
		}
	}
	grant := permission{
		ActorID: actorID, PatientID: patientID, Scope: scope,
		ExpiryUTC: expiryUTC, Active: true,
	}
	digest, err := hashCanonical(grant)
	if err != nil {
		return nil, fmt.Errorf("hash permission state: %w", err)
	}
	txID, err := newTxID("grant")
	if err != nil {
		return nil, err
	}
	timestamp := time.Now().UTC().Format(time.RFC3339Nano)
	record, err := LogEvent(ws, txID, actorID, patientID, "", "ACCESS_GRANTED", timestamp, digest)
	if err != nil {
		return nil, err
	}
	encoded, err := json.Marshal(grant)
	if err != nil {
		return nil, fmt.Errorf("serialize permission state: %w", err)
	}
	if err := ws.PutState(permissionKey(actorID, patientID), encoded); err != nil {
		return nil, fmt.Errorf("write permission state: %w", err)
	}
	record.Scope = scope
	record.ExpiryUTC = expiryUTC
	return record, nil
}

// RevokeAccess deactivates the assignment and emits an immutable ACCESS_REVOKED event.
func RevokeAccess(ws *MockWorldState, actorID, patientID string) (*AuditRecord, error) {
	if err := validateID(actorID, "actor_id", false); err != nil {
		return nil, err
	}
	if err := validateID(patientID, "patient_id", false); err != nil {
		return nil, err
	}
	grant := permission{ActorID: actorID, PatientID: patientID, Active: false}
	if encoded, err := ws.GetState(permissionKey(actorID, patientID)); err == nil {
		if err := json.Unmarshal(encoded, &grant); err != nil {
			return nil, fmt.Errorf("decode permission state: %w", err)
		}
		grant.Active = false
	}
	digest, err := hashCanonical(map[string]bool{"revoked": true})
	if err != nil {
		return nil, err
	}
	txID, err := newTxID("revoke")
	if err != nil {
		return nil, err
	}
	record, err := LogEvent(
		ws, txID, actorID, patientID, "", "ACCESS_REVOKED",
		time.Now().UTC().Format(time.RFC3339Nano), digest,
	)
	if err != nil {
		return nil, err
	}
	encoded, err := json.Marshal(grant)
	if err != nil {
		return nil, fmt.Errorf("serialize revoked permission: %w", err)
	}
	if err := ws.PutState(permissionKey(actorID, patientID), encoded); err != nil {
		return nil, fmt.Errorf("write revoked permission state: %w", err)
	}
	return record, nil
}

// CheckAccess verifies an active, unexpired assignment for the patient.
func CheckAccess(ws *MockWorldState, actorID, patientID string) (bool, error) {
	if err := validateID(actorID, "actor_id", false); err != nil {
		return false, err
	}
	if err := validateID(patientID, "patient_id", false); err != nil {
		return false, err
	}
	encoded, err := ws.GetState(permissionKey(actorID, patientID))
	if err != nil {
		return false, nil
	}
	var grant permission
	if err := json.Unmarshal(encoded, &grant); err != nil {
		return false, fmt.Errorf("decode permission state: %w", err)
	}
	if !grant.Active {
		return false, nil
	}
	if grant.ExpiryUTC != "" {
		expiry, err := time.Parse(time.RFC3339Nano, grant.ExpiryUTC)
		if err != nil {
			return false, fmt.Errorf("decode permission expiry: %w", err)
		}
		if !time.Now().UTC().Before(expiry) {
			return false, nil
		}
	}
	return true, nil
}

// VerifyEvent compares a recomputed SHA-256 digest with the immutable anchor.
func VerifyEvent(ws *MockWorldState, txID, recomputedSHA256 string) (bool, error) {
	if err := validateID(txID, "tx_id", false); err != nil {
		return false, err
	}
	if !sha256Hex.MatchString(recomputedSHA256) {
		return false, fmt.Errorf("recomputed_sha256 must be a 64-character hexadecimal digest")
	}
	encoded, err := ws.GetState("event:" + txID)
	if err != nil {
		return false, err
	}
	var record AuditRecord
	if err := json.Unmarshal(encoded, &record); err != nil {
		return false, fmt.Errorf("decode audit record: %w", err)
	}
	return strings.EqualFold(record.PayloadSHA256, recomputedSHA256), nil
}

func main() {
	state := NewMockWorldState()
	_, _ = GrantAccess(state, "nurse-demo", "patient-demo", "READ_WRITE", "")
	allowed, _ := CheckAccess(state, "nurse-demo", "patient-demo")
	fmt.Printf("Mock audit contract ready; demo assignment active: %t\n", allowed)
}
