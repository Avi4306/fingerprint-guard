import secrets
import uuid


def new_uuid() -> str:
    return str(uuid.uuid4())


def new_recipient_reference() -> str:
    """
    Public, opaque handle shown in the UI.
    This is NOT the fingerprint codeword.
    """
    return f"rcp_{secrets.token_hex(8)}"
