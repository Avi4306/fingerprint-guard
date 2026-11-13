"""
Recipient fingerprint codes.

Schemes
  rs      Reed-Solomon over GF(256). The payload holds the recipient's index in
          data bytes, plus parity bytes. Decoding corrects up to parity/2 corrupted
          bytes, or up to `parity` bytes flagged as unreliable (erasures).
          Identifies a single leaker exactly. Not collusion-resistant.

  tardos  Tardos-style codes. Each bit position j has a secret bias p_j drawn from
          the arcsine distribution on [cutoff, 1 - cutoff]. A recipient's codeword
          has bit c_j = 1 with probability p_j. Accusation scores sum agreement
          terms over reliable bits and are compared with a threshold.

  legacy_random  Phase 2 behaviour, kept for copies made before code generation existed.

All secret material is derived from the per-source key with HMAC-SHA256, so no
codebook is stored. Compromising the master key exposes every codeword.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import secrets
from dataclasses import dataclass
from statistics import NormalDist

import reedsolo

SCHEME_RS = "rs"
SCHEME_TARDOS = "tardos"
SCHEME_LEGACY = "legacy_random"
SCHEMES = (SCHEME_RS, SCHEME_TARDOS, SCHEME_LEGACY)


class CodeError(ValueError):
    """Invalid code parameters, or an assignment that cannot be made."""


def _uniform(key: bytes, label: str) -> float:
    """Keyed uniform value in (0, 1), deterministic for a given key and label."""
    digest = hmac.new(key, label.encode("utf-8"), hashlib.sha256).digest()
    return (int.from_bytes(digest[:8], "big") + 0.5) / 2**64


# ---------- Reed-Solomon ----------

@dataclass(frozen=True)
class RSDecode:
    ok: bool
    index: int | None
    erasures: int
    corrected_positions: int | None


class ReedSolomonScheme:
    name = SCHEME_RS

    def __init__(self, payload_bits: int, parity_bytes: int = 4) -> None:
        if payload_bits % 8 != 0 or payload_bits < 16:
            raise CodeError("RS payload_bits must be a multiple of 8 and at least 16")
        self.payload_bits = payload_bits
        self.total_bytes = payload_bits // 8
        if not 1 <= parity_bytes < self.total_bytes:
            raise CodeError("parity_bytes must leave at least one data byte")
        self.parity_bytes = parity_bytes
        self.data_bytes = self.total_bytes - parity_bytes
        self.capacity = 256**self.data_bytes
        self._rs = reedsolo.RSCodec(parity_bytes)

    def encode(self, index: int) -> str:
        if not 0 <= index < self.capacity:
            raise CodeError(f"Index {index} is outside the RS capacity of {self.capacity}")
        codeword = bytes(self._rs.encode(index.to_bytes(self.data_bytes, "big")))
        if len(codeword) != self.total_bytes:
            raise CodeError("RS encoder returned an unexpected length")
        return format(int.from_bytes(codeword, "big"), f"0{self.payload_bits}b")

    def decode(self, bits: list[int], confidence: list[float], erasure_below: float) -> RSDecode:
        """Decode bits. A byte with any bit below `erasure_below` confidence is an erasure."""
        if len(bits) != self.payload_bits or len(confidence) != self.payload_bits:
            raise CodeError(f"Expected {self.payload_bits} bits and confidences")

        raw = bytearray(
            int("".join("1" if b else "0" for b in bits), 2).to_bytes(self.total_bytes, "big")
        )
        erase = [
            i
            for i in range(self.total_bytes)
            if min(confidence[8 * i : 8 * i + 8]) < erasure_below
        ]
        try:
            result = self._rs.decode(raw, erase_pos=erase or None)
        except reedsolo.ReedSolomonError:
            return RSDecode(ok=False, index=None, erasures=len(erase), corrected_positions=None)

        message = bytes(result[0])
        errata = result[2] if len(result) > 2 else []
        return RSDecode(
            ok=True,
            index=int.from_bytes(message, "big"),
            erasures=len(erase),
            corrected_positions=len(errata),
        )


# ---------- Tardos ----------

def _contribution(codeword_bit: bool, observed: bool, p: float) -> float:
    """
    Tardos score term. Agreement contributes positively and disagreement negatively.
    The magnitudes are sqrt((1-p)/p) for a 1 and sqrt(p/(1-p)) for a 0.
    """
    a = math.sqrt((1.0 - p) / p)
    b = math.sqrt(p / (1.0 - p))
    if observed:
        return a if codeword_bit else -b
    return b if not codeword_bit else -a


class TardosScheme:
    name = SCHEME_TARDOS

    def __init__(self, key: bytes, source_id: str, length: int, cutoff: float = 0.05) -> None:
        if length < 32:
            raise CodeError("Tardos codes need at least 32 bits")
        if not 0.0 < cutoff < 0.5:
            raise CodeError("cutoff must be in (0, 0.5)")
        self.length = length
        self.cutoff = cutoff
        self._key = key
        self._source_id = source_id
        self._biases = self._derive_biases()

    def _derive_biases(self) -> list[float]:
        # theta uniform on [asin(sqrt(t)), pi/2 - asin(sqrt(t))] gives p = sin^2(theta)
        # with the arcsine density used by Tardos codes, on [t, 1 - t].
        lo = math.asin(math.sqrt(self.cutoff))
        hi = math.pi / 2 - lo
        biases: list[float] = []
        for j in range(self.length):
            theta = lo + _uniform(self._key, f"tardos-bias|{self._source_id}|{j}") * (hi - lo)
            biases.append(math.sin(theta) ** 2)
        return biases

    @property
    def biases(self) -> list[float]:
        return list(self._biases)

    def codeword(self, recipient_reference: str, attempt: int = 0) -> str:
        bits: list[str] = []
        for j, p in enumerate(self._biases):
            u = _uniform(self._key, f"tardos-word|{self._source_id}|{recipient_reference}|{attempt}|{j}")
            bits.append("1" if u < p else "0")
        return "".join(bits)

    def score(self, decoded: list[int], mask: list[bool], codeword: str) -> float:
        if len(decoded) != self.length or len(mask) != self.length or len(codeword) != self.length:
            raise CodeError("Length mismatch in Tardos scoring")
        total = 0.0
        for j, p in enumerate(self._biases):
            if mask[j]:
                total += _contribution(codeword[j] == "1", decoded[j] == 1, p)
        return total

    @staticmethod
    def threshold(effective_bits: int, n_candidates: int, fpr: float) -> float:
        """
        Accusation threshold under the null (innocent) hypothesis. Scores are
        approximately N(0, effective_bits), so the threshold is the normal quantile
        for fpr / n_candidates, scaled by sqrt(effective_bits). Approximate.
        """
        if effective_bits <= 0:
            raise CodeError("No reliable bits to score")
        z = NormalDist().inv_cdf(1.0 - fpr / max(1, n_candidates))
        return z * math.sqrt(effective_bits)


def tardos_length_bound(n_recipients: int, coalition_size: int, fpr: float) -> int:
    """Conservative Tardos code length, roughly 100 c^2 ln(n / eps). For planning only."""
    return math.ceil(100 * coalition_size**2 * math.log(n_recipients / fpr))


# ---------- Assignment ----------

class PayloadAssigner:
    """
    Produces a unique payload for each recipient of one source image.
    `taken` and `used_indexes` describe what is already assigned to that source.
    """

    def __init__(
        self,
        *,
        scheme: str,
        source_id: str,
        key: bytes,
        payload_bits: int,
        taken: set[str],
        used_indexes: set[int],
        rs_parity_bytes: int = 4,
        tardos_cutoff: float = 0.05,
    ) -> None:
        if scheme not in SCHEMES:
            raise CodeError(f"Unknown fingerprint scheme: {scheme}")
        self.scheme = scheme
        self.payload_bits = payload_bits
        self.taken = taken
        self.used_indexes = used_indexes
        self._rs = ReedSolomonScheme(payload_bits, rs_parity_bytes) if scheme == SCHEME_RS else None
        self._tardos = (
            TardosScheme(key, source_id, payload_bits, tardos_cutoff) if scheme == SCHEME_TARDOS else None
        )
        self._next_index = 0

    def assign(self, recipient_reference: str) -> tuple[str, int | None]:
        """Return (payload, recipient_index). The index is None for non-RS schemes."""
        if self.scheme == SCHEME_RS:
            return self._assign_rs()
        if self.scheme == SCHEME_TARDOS:
            return self._assign_tardos(recipient_reference)
        return self._assign_random()

    def _assign_rs(self) -> tuple[str, int]:
        assert self._rs is not None
        index = self._next_index
        while index in self.used_indexes:
            index += 1
        if index >= self._rs.capacity:
            raise CodeError("The RS index space for this source is exhausted")
        payload = self._rs.encode(index)
        if payload in self.taken:
            raise CodeError("RS payload collision")
        self.used_indexes.add(index)
        self.taken.add(payload)
        self._next_index = index + 1
        return payload, index

    def _assign_tardos(self, recipient_reference: str) -> tuple[str, None]:
        assert self._tardos is not None
        for attempt in range(8):
            word = self._tardos.codeword(recipient_reference, attempt)
            if word not in self.taken:
                self.taken.add(word)
                return word, None
        raise CodeError("Could not derive a unique Tardos codeword for this recipient")

    def _assign_random(self) -> tuple[str, None]:
        for _ in range(32):
            candidate = format(secrets.randbits(self.payload_bits), f"0{self.payload_bits}b")
            if candidate not in self.taken:
                self.taken.add(candidate)
                return candidate, None
        raise CodeError("Could not generate a unique payload")
