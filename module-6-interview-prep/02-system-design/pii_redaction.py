"""
PII Redaction & Recovery System
================================

Production-grade system for:
1. Detecting and masking PIIs at input
2. Storing redaction mappings
3. Recovering original PIIs at output
4. Audit logging for compliance

Interview Pattern:
  - Always redact at input (prevent LLM exposure)
  - Store mapping securely (encrypted)
  - Recover at output (user sees original)
  - Log all redactions (GDPR compliance)

Usage:
    redactor = PIIRedactor()
    
    # Redact input
    masked_text, mapping = redactor.redact("My SSN is 123-45-6789")
    # → masked_text: "My SSN is [SSN_0]"
    # → mapping: {"[SSN_0]": "123-45-6789"}
    
    # Process with LLM (using masked_text)
    response = llm.call(masked_text)
    
    # Recover output
    recovered = redactor.recover(response, mapping)
    # → "Your SSN 123-45-6789 is on file"
"""

import re
import json
import hashlib
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
from enum import Enum
from collections import defaultdict


# =============================================================================
# PII TYPES & PATTERNS
# =============================================================================

class PIIType(Enum):
    """Supported PII categories."""
    SSN = "ssn"
    CREDIT_CARD = "credit_card"
    EMAIL = "email"
    PHONE = "phone"
    NAME = "name"
    ADDRESS = "address"
    PASSPORT = "passport"
    DRIVER_LICENSE = "driver_license"
    BANK_ACCOUNT = "bank_account"
    IP_ADDRESS = "ip_address"
    DATE_OF_BIRTH = "date_of_birth"
    CUSTOM = "custom"


@dataclass
class PIIPattern:
    """Pattern definition for PII detection."""
    pii_type: PIIType
    regex: str
    replacement_prefix: str
    confidence: float = 1.0
    context_keywords: List[str] = field(default_factory=list)
    
    def compile(self):
        """Compile regex for efficiency."""
        return re.compile(self.regex, re.IGNORECASE)


# Standard PII patterns
STANDARD_PATTERNS = [
    PIIPattern(
        PIIType.SSN,
        r'\b\d{3}-\d{2}-\d{4}\b',
        'SSN',
        confidence=0.99
    ),
    PIIPattern(
        PIIType.CREDIT_CARD,
        r'\b(?:\d{4}[-\s]?){3}\d{4}\b',
        'CARD',
        confidence=0.95
    ),
    PIIPattern(
        PIIType.EMAIL,
        r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
        'EMAIL',
        confidence=0.99
    ),
    PIIPattern(
        PIIType.PHONE,
        r'\b(?:\+?1[-.\s]?)?\(?([0-9]{3})\)?[-.\s]?([0-9]{3})[-.\s]?([0-9]{4})\b',
        'PHONE',
        confidence=0.95
    ),
    PIIPattern(
        PIIType.PASSPORT,
        r'\b[A-Z]{1,2}\d{6,9}\b',
        'PASSPORT',
        confidence=0.85
    ),
    PIIPattern(
        PIIType.IP_ADDRESS,
        r'\b(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\b',
        'IP',
        confidence=0.99
    ),
    PIIPattern(
        PIIType.DATE_OF_BIRTH,
        r'\b(?:0?[1-9]|1[0-2])[/-](?:0?[1-9]|[12][0-9]|3[01])[/-](?:19|20)?\d{2}\b',
        'DOB',
        confidence=0.80
    ),
]


# =============================================================================
# REDACTION MAPPING & STORAGE
# =============================================================================

@dataclass
class RedactionRecord:
    """Single PII redaction record."""
    redaction_id: str
    pii_type: PIIType
    original_value: str
    masked_token: str
    created_at: datetime
    context: Optional[str] = None
    user_id: Optional[str] = None
    request_id: Optional[str] = None
    
    def to_dict(self):
        return {
            'redaction_id': self.redaction_id,
            'pii_type': self.pii_type.value,
            'masked_token': self.masked_token,
            'created_at': self.created_at.isoformat(),
            'context': self.context,
            'user_id': self.user_id,
            'request_id': self.request_id,
        }


@dataclass
class RedactionMapping:
    """Maps masked tokens to original values."""
    mapping: Dict[str, str]
    records: List[RedactionRecord]
    request_id: str
    created_at: datetime
    
    def to_dict(self):
        return {
            'request_id': self.request_id,
            'created_at': self.created_at.isoformat(),
            'records': [r.to_dict() for r in self.records],
            'token_count': len(self.mapping)
        }


class RedactionStore:
    """
    Secure storage for redaction mappings.
    
    In production:
      - Use encrypted database (e.g., AWS Secrets Manager)
      - Implement TTL (auto-delete after 24h)
      - Audit all access
      - Separate encryption keys per user
    """
    
    def __init__(self, ttl_hours: int = 24):
        self.ttl_hours = ttl_hours
        self._store: Dict[str, RedactionMapping] = {}
        self._audit_log: List[Dict] = []
    
    def save(self, mapping: RedactionMapping) -> str:
        """Save mapping, return request_id."""
        request_id = mapping.request_id
        self._store[request_id] = mapping
        
        # Audit log
        self._audit_log.append({
            'timestamp': datetime.now().isoformat(),
            'action': 'save',
            'request_id': request_id,
            'pii_count': len(mapping.mapping),
            'pii_types': list(set(r.pii_type.value for r in mapping.records))
        })
        
        return request_id
    
    def retrieve(self, request_id: str) -> Optional[RedactionMapping]:
        """Retrieve mapping by request_id."""
        mapping = self._store.get(request_id)
        
        if mapping:
            self._audit_log.append({
                'timestamp': datetime.now().isoformat(),
                'action': 'retrieve',
                'request_id': request_id
            })
        
        return mapping
    
    def delete(self, request_id: str):
        """Delete mapping (after recovery)."""
        if request_id in self._store:
            del self._store[request_id]
            self._audit_log.append({
                'timestamp': datetime.now().isoformat(),
                'action': 'delete',
                'request_id': request_id
            })
    
    def get_audit_log(self, request_id: Optional[str] = None) -> List[Dict]:
        """Get audit log for compliance."""
        if request_id:
            return [r for r in self._audit_log if r.get('request_id') == request_id]
        return self._audit_log


# =============================================================================
# PII REDACTOR
# =============================================================================

class PIIRedactor:
    """
    Main redaction engine.
    
    Interview Pattern:
      Q: "How do you prevent LLM from seeing sensitive data?"
      A: "Redact at input using regex + ML classifiers, store mapping,
          recover at output. This way the LLM never sees the real PII."
    """
    
    def __init__(
        self,
        patterns: List[PIIPattern] = None,
        store: RedactionStore = None,
        enable_ml_detection: bool = False
    ):
        self.patterns = patterns or STANDARD_PATTERNS
        self.compiled_patterns = {p.pii_type: p.compile() for p in self.patterns}
        self.store = store or RedactionStore()
        self.enable_ml_detection = enable_ml_detection
        
        # Statistics
        self.stats = defaultdict(int)
    
    def redact(
        self,
        text: str,
        user_id: Optional[str] = None,
        request_id: Optional[str] = None,
        custom_patterns: Dict[str, str] = None
    ) -> Tuple[str, RedactionMapping]:
        """
        Redact all PIIs from text.
        
        Args:
            text: Input text potentially containing PIIs
            user_id: User identifier for audit logging
            request_id: Request identifier (generated if not provided)
            custom_patterns: Additional regex patterns {name: pattern}
        
        Returns:
            (masked_text, mapping)
            - masked_text: Text with PIIs replaced by tokens
            - mapping: Maps tokens to original values + metadata
        """
        if not request_id:
            request_id = str(uuid.uuid4())[:8]
        
        masked_text = text
        mapping_dict = {}
        records = []
        
        # 1. Apply standard patterns
        for pattern in self.patterns:
            regex = self.compiled_patterns[pattern.pii_type]
            
            for match in regex.finditer(text):
                original = match.group(0)
                
                # Skip if already redacted
                if original in mapping_dict.values():
                    continue
                
                # Create token
                token_num = len(mapping_dict)
                token = f"[{pattern.replacement_prefix}_{token_num}]"
                
                # Store mapping
                mapping_dict[token] = original
                
                # Create record
                record = RedactionRecord(
                    redaction_id=str(uuid.uuid4())[:12],
                    pii_type=pattern.pii_type,
                    original_value=original,
                    masked_token=token,
                    created_at=datetime.now(),
                    user_id=user_id,
                    request_id=request_id,
                    context=text[max(0, match.start()-20):min(len(text), match.end()+20)]
                )
                records.append(record)
                
                # Replace in text
                masked_text = masked_text.replace(original, token)
                
                # Update stats
                self.stats[pattern.pii_type.value] += 1
        
        # 2. Apply custom patterns
        if custom_patterns:
            for name, pattern_str in custom_patterns.items():
                try:
                    regex = re.compile(pattern_str, re.IGNORECASE)
                    for match in regex.finditer(masked_text):
                        original = match.group(0)
                        
                        token_num = len(mapping_dict)
                        token = f"[{name.upper()}_{token_num}]"
                        
                        mapping_dict[token] = original
                        
                        record = RedactionRecord(
                            redaction_id=str(uuid.uuid4())[:12],
                            pii_type=PIIType.CUSTOM,
                            original_value=original,
                            masked_token=token,
                            created_at=datetime.now(),
                            user_id=user_id,
                            request_id=request_id
                        )
                        records.append(record)
                        
                        masked_text = masked_text.replace(original, token)
                        self.stats['custom'] += 1
                
                except re.error as e:
                    print(f"Invalid regex pattern '{name}': {e}")
        
        # 3. Create mapping object
        mapping = RedactionMapping(
            mapping=mapping_dict,
            records=records,
            request_id=request_id,
            created_at=datetime.now()
        )
        
        # 4. Store mapping
        self.store.save(mapping)
        
        return masked_text, mapping
    
    def recover(
        self,
        masked_text: str,
        mapping: RedactionMapping,
        delete_after: bool = True
    ) -> str:
        """
        Recover original PIIs in text.
        
        Args:
            masked_text: Text with PII tokens
            mapping: Redaction mapping from redact()
            delete_after: Delete mapping after recovery (security)
        
        Returns:
            Text with original PIIs restored
        """
        recovered_text = masked_text
        
        # Replace all tokens with original values
        for token, original in mapping.mapping.items():
            recovered_text = recovered_text.replace(token, original)
        
        # Delete mapping from store for security
        if delete_after:
            self.store.delete(mapping.request_id)
        
        return recovered_text
    
    def recover_by_request_id(
        self,
        masked_text: str,
        request_id: str,
        delete_after: bool = True
    ) -> str:
        """
        Recover using stored request_id.
        
        Useful when mapping isn't immediately available.
        """
        mapping = self.store.retrieve(request_id)
        if not mapping:
            raise ValueError(f"No mapping found for request_id: {request_id}")
        
        return self.recover(masked_text, mapping, delete_after)
    
    def get_stats(self) -> Dict:
        """Get redaction statistics."""
        return dict(self.stats)


# =============================================================================
# SELECTIVE RECOVERY (Advanced)
# =============================================================================

class SelectiveRecovery:
    """
    Recover only specific PII types.
    
    Use case: LLM output might reference some PIIs but not others.
    Only recover those that appear in output.
    """
    
    @staticmethod
    def recover_by_type(
        masked_text: str,
        mapping: RedactionMapping,
        pii_types: List[PIIType]
    ) -> str:
        """Recover only specified PII types."""
        recovered = masked_text
        
        for record in mapping.records:
            if record.pii_type in pii_types:
                recovered = recovered.replace(
                    record.masked_token,
                    record.original_value
                )
        
        return recovered
    
    @staticmethod
    def recover_matching_tokens(
        masked_text: str,
        mapping: RedactionMapping
    ) -> str:
        """Recover only tokens that appear in text."""
        recovered = masked_text
        
        for token, original in mapping.mapping.items():
            if token in masked_text:
                recovered = recovered.replace(token, original)
        
        return recovered


# =============================================================================
# CONTEXT-AWARE REDACTION (Advanced)
# =============================================================================

class ContextAwareRedactor:
    """
    Redact based on context (e.g., don't redact in code examples).
    
    Interview Pattern:
      Q: "What if the user's code example contains what looks like a PII?"
      A: "Use context awareness — if it's in a code block or example,
          don't redact. Use markers like ```code``` to skip sections."
    """
    
    def __init__(self, base_redactor: PIIRedactor):
        self.redactor = base_redactor
    
    def redact_with_context(
        self,
        text: str,
        skip_code_blocks: bool = True,
        skip_sections: List[Tuple[str, str]] = None
    ) -> Tuple[str, RedactionMapping]:
        """
        Redact with context awareness.
        
        Args:
            text: Input text
            skip_code_blocks: Don't redact inside ```...```
            skip_sections: List of (start_marker, end_marker) to skip
        
        Returns:
            (masked_text, mapping)
        """
        # Mark sections to skip
        skip_ranges = []
        
        # Mark code blocks
        if skip_code_blocks:
            for match in re.finditer(r'```.*?```', text, re.DOTALL):
                skip_ranges.append((match.start(), match.end()))
        
        # Mark custom sections
        if skip_sections:
            for start_marker, end_marker in skip_sections:
                for match in re.finditer(
                    f'{re.escape(start_marker)}.*?{re.escape(end_marker)}',
                    text,
                    re.DOTALL
                ):
                    skip_ranges.append((match.start(), match.end()))
        
        # Redact only non-skipped regions
        masked_text = text
        mapping_dict = {}
        records = []
        
        for pattern in self.redactor.patterns:
            regex = self.redactor.compiled_patterns[pattern.pii_type]
            
            for match in regex.finditer(text):
                # Check if match is in skip range
                in_skip_range = any(
                    start <= match.start() < end
                    for start, end in skip_ranges
                )
                
                if in_skip_range:
                    continue
                
                original = match.group(0)
                token_num = len(mapping_dict)
                token = f"[{pattern.replacement_prefix}_{token_num}]"
                
                mapping_dict[token] = original
                
                record = RedactionRecord(
                    redaction_id=str(uuid.uuid4())[:12],
                    pii_type=pattern.pii_type,
                    original_value=original,
                    masked_token=token,
                    created_at=datetime.now()
                )
                records.append(record)
                
                masked_text = masked_text.replace(original, token)
        
        mapping = RedactionMapping(
            mapping=mapping_dict,
            records=records,
            request_id=str(uuid.uuid4())[:8],
            created_at=datetime.now()
        )
        
        return masked_text, mapping


# =============================================================================
# DEMO & TESTING
# =============================================================================

def demo_basic_redaction():
    print("\n" + "="*70)
    print("DEMO 1: Basic Redaction & Recovery")
    print("="*70)
    
    redactor = PIIRedactor()
    
    # Input with multiple PIIs
    input_text = """
    Customer: John Smith
    Email: john.smith@company.com
    Phone: (555) 123-4567
    SSN: 123-45-6789
    Credit Card: 4532-1234-5678-9010
    
    Please process this customer's order.
    """
    
    print("\n📥 INPUT:")
    print(input_text)
    
    # Redact
    masked_text, mapping = redactor.redact(input_text, user_id="user_123")
    
    print("\n🔒 MASKED (sent to LLM):")
    print(masked_text)
    
    print("\n📋 MAPPING:")
    for token, original in mapping.mapping.items():
        print(f"  {token} → {original}")
    
    # Simulate LLM response
    llm_response = f"I've processed the order for [EMAIL_0]. Their phone is [PHONE_0]."
    
    print("\n🤖 LLM RESPONSE (with masked tokens):")
    print(llm_response)
    
    # Recover
    recovered = redactor.recover(llm_response, mapping)
    
    print("\n✅ RECOVERED (shown to user):")
    print(recovered)
    
    print("\n📊 STATS:")
    print(f"  PIIs redacted: {mapping.mapping}")
    print(f"  Redaction types: {redactor.get_stats()}")


def demo_selective_recovery():
    print("\n" + "="*70)
    print("DEMO 2: Selective Recovery (Only Specific PII Types)")
    print("="*70)
    
    redactor = PIIRedactor()
    
    input_text = "Contact john@example.com or call 555-123-4567. SSN: 123-45-6789"
    
    masked_text, mapping = redactor.redact(input_text)
    
    print("\n📥 INPUT:")
    print(input_text)
    
    print("\n🔒 MASKED:")
    print(masked_text)
    
    # Recover only email and phone, NOT SSN
    recovered = SelectiveRecovery.recover_by_type(
        masked_text,
        mapping,
        pii_types=[PIIType.EMAIL, PIIType.PHONE]
    )
    
    print("\n✅ RECOVERED (email + phone only, SSN stays masked):")
    print(recovered)


def demo_context_aware():
    print("\n" + "="*70)
    print("DEMO 3: Context-Aware Redaction (Skip Code Blocks)")
    print("="*70)
    
    base_redactor = PIIRedactor()
    context_redactor = ContextAwareRedactor(base_redactor)
    
    input_text = """
    My email is john@example.com.
    
    Here's a code example:
    ```python
    # Mock test data
    email = "test@example.com"
    phone = "555-123-4567"
    ```
    
    Please use my real email: jane@company.com
    """
    
    print("\n📥 INPUT (with code block):")
    print(input_text)
    
    # Redact with context awareness
    masked_text, mapping = context_redactor.redact_with_context(
        input_text,
        skip_code_blocks=True
    )
    
    print("\n🔒 MASKED (code block preserved):")
    print(masked_text)
    
    print("\n📋 MAPPING (only real emails redacted):")
    for token, original in mapping.mapping.items():
        print(f"  {token} → {original}")


def demo_audit_logging():
    print("\n" + "="*70)
    print("DEMO 4: Audit Logging (GDPR Compliance)")
    print("="*70)
    
    store = RedactionStore()
    redactor = PIIRedactor(store=store)
    
    # Redact
    text1 = "My SSN is 123-45-6789"
    masked1, mapping1 = redactor.redact(text1, user_id="user_123")
    
    # Retrieve
    retrieved = store.retrieve(mapping1.request_id)
    
    # Delete
    store.delete(mapping1.request_id)
    
    print("\n📋 AUDIT LOG:")
    for entry in store.get_audit_log():
        print(f"  {entry['timestamp']}: {entry['action']} - {entry}")
    
    print("\n🔍 AUDIT LOG FOR REQUEST:")
    for entry in store.get_audit_log(mapping1.request_id):
        print(f"  {entry}")


def demo_custom_patterns():
    print("\n" + "="*70)
    print("DEMO 5: Custom PII Patterns")
    print("="*70)
    
    redactor = PIIRedactor()
    
    input_text = "Order #ORD-2024-12345 for customer ID CUST-98765"
    
    custom_patterns = {
        "order_id": r"ORD-\d{4}-\d{5}",
        "customer_id": r"CUST-\d{5}"
    }
    
    print("\n📥 INPUT:")
    print(input_text)
    
    masked_text, mapping = redactor.redact(
        input_text,
        custom_patterns=custom_patterns
    )
    
    print("\n🔒 MASKED:")
    print(masked_text)
    
    print("\n📋 MAPPING:")
    for token, original in mapping.mapping.items():
        print(f"  {token} → {original}")


def main():
    print("\n" + "="*70)
    print("   PII REDACTION & RECOVERY SYSTEM")
    print("   Production-Grade Privacy Protection")
    print("="*70)
    
    demo_basic_redaction()
    demo_selective_recovery()
    demo_context_aware()
    demo_audit_logging()
    demo_custom_patterns()
    
    print("\n" + "="*70)
    print("   ALL DEMOS COMPLETE")
    print("="*70)
    print("\n✅ Key Takeaways:")
    print("  1. Redact PIIs at input → LLM never sees real data")
    print("  2. Store mapping securely → recover at output")
    print("  3. Use selective recovery → only restore what's needed")
    print("  4. Context awareness → don't redact in code examples")
    print("  5. Audit logging → GDPR compliance")


if __name__ == "__main__":
    main()
