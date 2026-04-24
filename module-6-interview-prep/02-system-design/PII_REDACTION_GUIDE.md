# PII Redaction & Recovery in Production Systems
## Complete Guide for Interview & Implementation

---

## Overview

**Problem:** LLMs should never see sensitive Personally Identifiable Information (PII).

**Solution:** 
1. **Redact at input** — Replace PIIs with tokens before LLM sees them
2. **Store mapping securely** — Keep original values encrypted
3. **Recover at output** — Restore original PIIs in response
4. **Audit everything** — Log all redactions for GDPR compliance

**Interview Pattern:**
> "I'd implement a three-layer PII protection system: redact sensitive data at input using regex + ML classifiers, store the mapping in an encrypted store with TTL, and recover the original values at output. This way the LLM never sees real PII, but users get complete responses."

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        USER INPUT                                │
│  "My SSN is 123-45-6789, email john@example.com"               │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                  INPUT GUARDRAILS                                │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │ PII REDACTION LAYER                                      │  │
│  │                                                          │  │
│  │ 1. Regex patterns (SSN, email, phone, etc.)            │  │
│  │ 2. ML classifier (contextual detection)                │  │
│  │ 3. Custom patterns (domain-specific)                   │  │
│  │                                                          │  │
│  │ Output: Masked text + Mapping                           │  │
│  └──────────────────────────────────────────────────────────┘  │
└────────────────────────┬────────────────────────────────────────┘
                         │
                         ▼
        Masked: "My SSN is [SSN_0], email [EMAIL_1]"
        Mapping: {
          "[SSN_0]": "123-45-6789",
          "[EMAIL_1]": "john@example.com"
        }
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                  SECURE STORAGE                                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │ REDACTION STORE (Encrypted)                              │  │
│  │                                                          │  │
│  │ request_id: "abc123"                                    │  │
│  │ mapping: {[SSN_0]: "123-45-6789", ...}                 │  │
│  │ ttl: 24 hours (auto-delete)                            │  │
│  │ audit_log: [save, retrieve, delete]                    │  │
│  └──────────────────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                    LLM PROCESSING                                │
│  Input: "My SSN is [SSN_0], email [EMAIL_1]"                  │
│  (LLM never sees real PII)                                      │
│  Output: "Your SSN [SSN_0] is on file..."                      │
└────────────────────────────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                  OUTPUT GUARDRAILS                               │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │ PII RECOVERY LAYER                                       │  │
│  │                                                          │  │
│  │ 1. Retrieve mapping from store                          │  │
│  │ 2. Replace tokens with original values                  │  │
│  │ 3. Selective recovery (only needed types)               │  │
│  │ 4. Delete mapping after recovery (security)             │  │
│  └──────────────────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                      USER OUTPUT                                 │
│  "Your SSN 123-45-6789 is on file..."                          │
│  (User sees original PII, LLM never did)                        │
└─────────────────────────────────────────────────────────────────┘
```

---

## Implementation Steps

### Step 1: Detect PII Types

```python
from enum import Enum

class PIIType(Enum):
    SSN = "ssn"                    # 123-45-6789
    CREDIT_CARD = "credit_card"    # 4532-1234-5678-9010
    EMAIL = "email"                # john@example.com
    PHONE = "phone"                # (555) 123-4567
    PASSPORT = "passport"          # A12345678
    IP_ADDRESS = "ip_address"      # 192.168.1.1
    DATE_OF_BIRTH = "date_of_birth" # 01/15/1990
    CUSTOM = "custom"              # Domain-specific
```

### Step 2: Define Regex Patterns

```python
PATTERNS = {
    PIIType.SSN: r'\b\d{3}-\d{2}-\d{4}\b',
    PIIType.CREDIT_CARD: r'\b(?:\d{4}[-\s]?){3}\d{4}\b',
    PIIType.EMAIL: r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
    PIIType.PHONE: r'\b(?:\+?1[-.\s]?)?\(?([0-9]{3})\)?[-.\s]?([0-9]{3})[-.\s]?([0-9]{4})\b',
    PIIType.IP_ADDRESS: r'\b(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\b',
}
```

### Step 3: Redact Input

```python
def redact(text: str, user_id: str = None) -> Tuple[str, Dict]:
    """
    Replace all PIIs with tokens.
    
    Returns:
        (masked_text, mapping)
    """
    masked_text = text
    mapping = {}
    
    for pii_type, pattern in PATTERNS.items():
        regex = re.compile(pattern, re.IGNORECASE)
        
        for match in regex.finditer(text):
            original = match.group(0)
            token = f"[{pii_type.value.upper()}_{len(mapping)}]"
            
            mapping[token] = original
            masked_text = masked_text.replace(original, token)
    
    # Store mapping securely
    store.save(request_id, mapping, user_id=user_id)
    
    return masked_text, mapping
```

**Example:**
```
Input:  "My SSN is 123-45-6789, email john@example.com"
Output: "My SSN is [SSN_0], email [EMAIL_1]"
Mapping: {
    "[SSN_0]": "123-45-6789",
    "[EMAIL_1]": "john@example.com"
}
```

### Step 4: Process with LLM

```python
# LLM never sees real PII
masked_input = "[SSN_0], email [EMAIL_1]"
llm_response = llm.call(masked_input)
# → "Your SSN [SSN_0] is on file"
```

### Step 5: Recover Output

```python
def recover(masked_text: str, mapping: Dict) -> str:
    """Replace tokens with original values."""
    recovered = masked_text
    
    for token, original in mapping.items():
        recovered = recovered.replace(token, original)
    
    # Delete mapping after recovery (security)
    store.delete(request_id)
    
    return recovered
```

**Example:**
```
Input:  "Your SSN [SSN_0] is on file"
Output: "Your SSN 123-45-6789 is on file"
```

---

## Advanced Patterns

### Pattern 1: Selective Recovery

**Use case:** Only recover PIIs that appear in the output.

```python
def recover_matching_tokens(masked_text: str, mapping: Dict) -> str:
    """Only recover tokens that actually appear in text."""
    recovered = masked_text
    
    for token, original in mapping.items():
        if token in masked_text:  # Only if token appears
            recovered = recovered.replace(token, original)
    
    return recovered
```

**Example:**
```
LLM output: "I found [EMAIL_1] but not [SSN_0]"
Recovered:  "I found john@example.com but not [SSN_0]"
(SSN stays masked because it wasn't in output)
```

### Pattern 2: Type-Specific Recovery

**Use case:** Recover only certain PII types.

```python
def recover_by_type(
    masked_text: str, 
    mapping: Dict, 
    pii_types: List[PIIType]
) -> str:
    """Recover only specified PII types."""
    recovered = masked_text
    
    for token, original in mapping.items():
        # Extract type from token: [SSN_0] → SSN
        token_type = token.split('_')[0][1:]
        
        if any(t.value.upper() == token_type for t in pii_types):
            recovered = recovered.replace(token, original)
    
    return recovered
```

**Example:**
```
# Only recover emails, keep SSN masked
recover_by_type(text, mapping, pii_types=[PIIType.EMAIL])
```

### Pattern 3: Context-Aware Redaction

**Use case:** Don't redact PIIs in code examples or documentation.

```python
def redact_with_context(text: str, skip_code_blocks: bool = True) -> Tuple[str, Dict]:
    """Redact but skip code blocks."""
    
    # Find code block ranges
    skip_ranges = []
    for match in re.finditer(r'```.*?```', text, re.DOTALL):
        skip_ranges.append((match.start(), match.end()))
    
    # Redact only outside code blocks
    masked_text = text
    mapping = {}
    
    for pii_type, pattern in PATTERNS.items():
        regex = re.compile(pattern, re.IGNORECASE)
        
        for match in regex.finditer(text):
            # Skip if in code block
            if any(start <= match.start() < end for start, end in skip_ranges):
                continue
            
            original = match.group(0)
            token = f"[{pii_type.value.upper()}_{len(mapping)}]"
            mapping[token] = original
            masked_text = masked_text.replace(original, token)
    
    return masked_text, mapping
```

**Example:**
```
Input:
  My email is john@example.com.
  
  ```python
  email = "test@example.com"  # Don't redact this
  ```
  
  Contact me at jane@company.com

Output:
  My email is [EMAIL_0].
  
  ```python
  email = "test@example.com"  # Preserved
  ```
  
  Contact me at [EMAIL_1]
```

### Pattern 4: Custom PII Patterns

**Use case:** Domain-specific PIIs (order IDs, customer IDs, etc.).

```python
def redact_with_custom(
    text: str, 
    custom_patterns: Dict[str, str]
) -> Tuple[str, Dict]:
    """
    Add custom regex patterns.
    
    Args:
        custom_patterns: {"order_id": r"ORD-\d{4}-\d{5}", ...}
    """
    masked_text = text
    mapping = {}
    
    for name, pattern_str in custom_patterns.items():
        regex = re.compile(pattern_str, re.IGNORECASE)
        
        for match in regex.finditer(text):
            original = match.group(0)
            token = f"[{name.upper()}_{len(mapping)}]"
            mapping[token] = original
            masked_text = masked_text.replace(original, token)
    
    return masked_text, mapping
```

**Example:**
```
custom_patterns = {
    "order_id": r"ORD-\d{4}-\d{5}",
    "customer_id": r"CUST-\d{5}"
}

Input:  "Order ORD-2024-12345 for customer CUST-98765"
Output: "Order [ORDER_ID_0] for customer [CUSTOMER_ID_1]"
```

---

## Secure Storage

### Requirements

```
✓ Encryption at rest (AES-256)
✓ Encryption in transit (TLS)
✓ TTL (auto-delete after 24h)
✓ Access control (only authorized services)
✓ Audit logging (all access)
✓ Separate keys per user/request
```

### Implementation Options

| Option | Pros | Cons | Best For |
|--------|------|------|----------|
| **AWS Secrets Manager** | Managed, encrypted, audit logs | Cost, latency | Production at scale |
| **Encrypted Redis** | Fast, TTL support, simple | Requires ops | High-throughput systems |
| **PostgreSQL + pgcrypto** | ACID, audit trail, flexible | Slower | Compliance-heavy |
| **In-memory (dev only)** | Simple, fast | No persistence | Development/testing |

### Example: Encrypted Store

```python
import boto3
from cryptography.fernet import Fernet

class SecureRedactionStore:
    def __init__(self):
        self.secrets_client = boto3.client('secretsmanager')
        self.cipher = Fernet(os.getenv('ENCRYPTION_KEY'))
    
    def save(self, request_id: str, mapping: Dict, ttl_hours: int = 24):
        """Save encrypted mapping."""
        # Encrypt mapping
        encrypted = self.cipher.encrypt(
            json.dumps(mapping).encode()
        )
        
        # Store in Secrets Manager with TTL
        self.secrets_client.create_secret(
            Name=f"redaction/{request_id}",
            SecretString=encrypted.decode(),
            Tags=[
                {'Key': 'TTL', 'Value': str(ttl_hours)},
                {'Key': 'CreatedAt', 'Value': datetime.now().isoformat()}
            ]
        )
    
    def retrieve(self, request_id: str) -> Dict:
        """Retrieve and decrypt mapping."""
        try:
            response = self.secrets_client.get_secret_value(
                SecretId=f"redaction/{request_id}"
            )
            encrypted = response['SecretString'].encode()
            decrypted = self.cipher.decrypt(encrypted)
            return json.loads(decrypted)
        except self.secrets_client.exceptions.ResourceNotFoundException:
            return None
    
    def delete(self, request_id: str):
        """Delete mapping."""
        self.secrets_client.delete_secret(
            SecretId=f"redaction/{request_id}",
            ForceDeleteWithoutRecovery=True
        )
```

---

## GDPR Compliance

### Audit Logging

```python
@dataclass
class AuditLog:
    timestamp: datetime
    action: str  # 'redact', 'retrieve', 'recover', 'delete'
    request_id: str
    user_id: str
    pii_types: List[str]
    ip_address: str
    status: str  # 'success', 'failure'

def log_redaction(user_id: str, pii_types: List[str], request_id: str):
    """Log all redaction actions."""
    audit = AuditLog(
        timestamp=datetime.now(),
        action='redact',
        request_id=request_id,
        user_id=user_id,
        pii_types=pii_types,
        ip_address=request.remote_addr,
        status='success'
    )
    
    # Store in immutable audit log
    audit_db.insert(audit)
```

### Data Subject Rights

```python
def get_user_pii_history(user_id: str) -> List[Dict]:
    """
    GDPR Right to Access:
    Return all PIIs processed for a user.
    """
    records = audit_db.query(
        "SELECT * FROM audit_logs WHERE user_id = ?",
        (user_id,)
    )
    return [r.to_dict() for r in records]

def delete_user_pii(user_id: str):
    """
    GDPR Right to Erasure:
    Delete all stored mappings for a user.
    """
    # Find all request_ids for user
    requests = audit_db.query(
        "SELECT DISTINCT request_id FROM audit_logs WHERE user_id = ?",
        (user_id,)
    )
    
    # Delete from store
    for req in requests:
        store.delete(req.request_id)
    
    # Log deletion
    audit_db.insert({
        'action': 'delete_user_data',
        'user_id': user_id,
        'timestamp': datetime.now()
    })
```

---

## Integration with Production System

### In FastAPI

```python
from fastapi import FastAPI, Request
from typing import Optional

app = FastAPI()
redactor = PIIRedactor()

@app.post("/chat")
async def chat(request: Request):
    body = await request.json()
    user_message = body["message"]
    user_id = body.get("user_id")
    
    # 1. REDACT INPUT
    masked_message, mapping = redactor.redact(
        user_message,
        user_id=user_id
    )
    
    # 2. CALL LLM (with masked input)
    llm_response = await llm.call(masked_message)
    
    # 3. RECOVER OUTPUT
    recovered_response = redactor.recover(
        llm_response,
        mapping
    )
    
    return {"response": recovered_response}
```

### In LangChain

```python
from langchain.callbacks import BaseCallbackHandler

class PIIRedactionCallback(BaseCallbackHandler):
    def __init__(self, redactor: PIIRedactor):
        self.redactor = redactor
        self.mapping = None
    
    def on_llm_start(self, serialized, prompts, **kwargs):
        """Redact before LLM call."""
        redacted_prompts = []
        
        for prompt in prompts:
            masked, mapping = self.redactor.redact(prompt)
            redacted_prompts.append(masked)
            self.mapping = mapping
        
        # Update prompts
        kwargs['prompts'] = redacted_prompts
    
    def on_llm_end(self, response, **kwargs):
        """Recover after LLM call."""
        if self.mapping and response.generations:
            for generation in response.generations[0]:
                generation.text = self.redactor.recover(
                    generation.text,
                    self.mapping
                )

# Usage
chain = llm_chain.with_config(
    callbacks=[PIIRedactionCallback(redactor)]
)
```

---

## Testing & Validation

### Unit Tests

```python
def test_redact_ssn():
    redactor = PIIRedactor()
    text = "My SSN is 123-45-6789"
    masked, mapping = redactor.redact(text)
    
    assert "[SSN_0]" in masked
    assert mapping["[SSN_0]"] == "123-45-6789"

def test_recover():
    redactor = PIIRedactor()
    text = "My SSN is 123-45-6789"
    masked, mapping = redactor.redact(text)
    
    recovered = redactor.recover(masked, mapping)
    assert recovered == text

def test_multiple_piis():
    redactor = PIIRedactor()
    text = "Email john@example.com, phone 555-123-4567"
    masked, mapping = redactor.redact(text)
    
    assert len(mapping) == 2
    assert "[EMAIL_0]" in masked
    assert "[PHONE_1]" in masked

def test_context_aware():
    redactor = ContextAwareRedactor(PIIRedactor())
    text = """
    My email: john@example.com
    ```python
    email = "test@example.com"
    ```
    """
    masked, mapping = redactor.redact_with_context(text)
    
    # Only 1 email redacted (not the one in code)
    assert len(mapping) == 1
```

---

## Interview Q&A

**Q: How do you prevent LLMs from seeing sensitive data?**

A: "I implement a three-layer redaction system. First, at input, I use regex patterns and ML classifiers to detect PIIs (SSN, email, credit card, etc.) and replace them with tokens like [SSN_0]. The LLM never sees the real data. Second, I store the mapping securely in an encrypted store with TTL (auto-delete after 24h). Third, at output, I recover the original values by replacing tokens with their originals. This way users get complete responses while the LLM was never exposed to sensitive data."

**Q: What if the LLM output references a PII that wasn't in the input?**

A: "Good question. I use selective recovery — only restore tokens that actually appear in the output. If the LLM generates a new SSN (hallucination), it stays masked. I also log all redactions for audit purposes."

**Q: How do you handle domain-specific PIIs?**

A: "I support custom regex patterns. For example, if order IDs are sensitive, I can define a pattern like `ORD-\d{4}-\d{5}` and redact them the same way. This is configurable per use case."

**Q: What about GDPR compliance?**

A: "I maintain an immutable audit log of all redactions — when they occurred, which user, which PII types. I also implement data subject rights: right to access (return all PIIs processed for a user) and right to erasure (delete all stored mappings). The TTL ensures data doesn't persist indefinitely."

**Q: Performance impact?**

A: "Redaction is fast — regex matching on typical inputs is < 50ms. Storage is minimal (just tokens and originals). The main cost is the secure store lookup, which I optimize with caching. For high-throughput systems, I'd use Redis with encryption."

---

## Checklist for Production

- [ ] Implement regex patterns for all relevant PII types
- [ ] Add custom patterns for domain-specific PIIs
- [ ] Set up encrypted secure storage (Secrets Manager, Redis, etc.)
- [ ] Implement TTL (auto-delete after 24h)
- [ ] Add audit logging for all redactions
- [ ] Implement GDPR data subject rights
- [ ] Test with real data (in staging)
- [ ] Monitor redaction performance (< 50ms)
- [ ] Document PII types and patterns
- [ ] Train team on PII handling
- [ ] Set up alerts for redaction failures
- [ ] Regular security audits

---

## References

- `pii_redaction.py` — Full implementation with 5 demos
- `production_patterns.py` — Integration with other patterns
- GDPR: https://gdpr-info.eu/
- CCPA: https://oag.ca.gov/privacy/ccpa
