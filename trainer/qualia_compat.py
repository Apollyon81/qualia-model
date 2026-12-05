"""Qualia compatibility wrapper — local no-op implementation for qualia.* API.

Substitui a API antiga do Qualia (add_evidence, table, style, save_figure, colors)
por implementação local que salva JSON/figuras no disco, sem precisar do Qualia Cloud.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

# Diretório para artifacts locais
LOCAL_ARTIFACTS = Path("artifacts")
LOCAL_ARTIFACTS.mkdir(exist_ok=True)

# Paleta de cores padrão (mock)
colors = {
    "primary": "#1f77b4",
    "secondary": "#ff7f0e",
    "success": "#2ca02c",
    "danger": "#d62728",
    "warning": "#ff7f0e",
    "info": "#17a2b8",
    "light": "#f8f9fa",
    "dark": "#343a40",
}

@dataclass
class EvidenceRecord:
    key: str
    description: str
    timestamp: float
    data: Optional[Dict[str, Any]] = None

@dataclass
class TableRecord:
    name: str
    rows: List[Dict[str, Any]]
    timestamp: float

# Storage local
_evidence_store: List[EvidenceRecord] = []
_tables: Dict[str, TableRecord] = {}

def add_evidence(key: str, description: str = "", **kwargs) -> Dict[str, Any]:
    """Registra evidência localmente (substitui qualia.add_evidence)."""
    record = EvidenceRecord(
        key=key,
        description=description,
        timestamp=time.time(),
        data=kwargs if kwargs else None
    )
    _evidence_store.append(record)
    
    # Salva no disco
    evidence_file = LOCAL_ARTIFACTS / f"evidence_{key}.json"
    with open(evidence_file, "w", encoding="utf-8") as f:
        json.dump(asdict(record), f, indent=2, ensure_ascii=False)
    
    print(f"[qualia_compat] Evidence recorded: {key} -> {evidence_file}")
    
    # Return awaitable for async compatibility
    class _AwaitableResult:
        def __await__(self):
            async def _coro():
                return {"key": key, "status": "recorded_locally"}
            return _coro().__await__()
    
    return _AwaitableResult()

def table(name: str, title: str = "") -> "LocalTable":
    """Cria/obtém tabela local (substitui qualia.table)."""
    if name not in _tables:
        _tables[name] = TableRecord(name=name, rows=[], timestamp=time.time())
    return LocalTable(name, title=title)

class LocalTable:
    """Compat local das tabelas do SDK Qualia Cloud (qualia_tables.py).

    O SDK real faz ``write()`` em buffer e ``flush()`` envia/persiste as
    linhas, devolvendo o último recibo. Aqui o "envio" é a gravação em disco
    em ``artifacts/table_<nome>.json``, com a mesma semântica de recibo.
    """

    def __init__(self, name: str, title: str = "", replace_own: bool = False):
        self.name = name
        self.title = title
        self.table_id = name
        self._replace_own = replace_own
        self._pending: Optional[Dict[str, Any]] = None
        self._flushed_at: Optional[float] = None

    def _ensure(self) -> TableRecord:
        if self.name not in _tables:
            _tables[self.name] = TableRecord(
                name=self.name, rows=[], timestamp=time.time()
            )
        return _tables[self.name]

    def _persist(self) -> Dict[str, Any]:
        rec = self._ensure()
        rec.timestamp = time.time()
        table_file = LOCAL_ARTIFACTS / f"table_{self.name}.json"
        with open(table_file, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "name": self.name,
                    "title": self.title,
                    "table_id": self.table_id,
                    "rows": rec.rows,
                    "timestamp": rec.timestamp,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
        return {
            "table_id": self.table_id,
            "buffered_rows": 0,
            "rows_persisted": len(rec.rows),
            "path": str(table_file),
        }

    async def write(
        self,
        rows: List[Dict[str, Any]],
        row_ids: Optional[List[str]] = None,
        mode: str = "append",
        write_id: Optional[str] = None,
        expected_revision: Optional[int] = None,
    ):
        """Acumula linhas em buffer; ``flush()`` é quem persiste e devolve recibo."""
        if not isinstance(rows, list):
            raise TypeError("write() takes a list of records")
        if mode not in {"append", "patch", "replace"}:
            raise ValueError(f"Unknown write mode: {mode}")
        if row_ids is not None and len(row_ids) != len(rows):
            raise ValueError("row_ids must match rows length")
        self._pending = {
            "rows": list(rows),
            "row_ids": list(row_ids) if row_ids is not None else None,
            "mode": mode,
            "write_id": write_id,
            "expected_revision": expected_revision,
        }
        # Compat com called-await: o SDK devolve _Buffered, que não confirma.
        return {"table_id": self.table_id, "buffered_rows": len(rows)}

    async def flush(self) -> Dict[str, Any]:
        """Persiste o buffer e espera a confirmação — como no SDK real.

        ``write()`` apenas acumula; ``flush()`` envia as linhas pendentes e
        devolve o recibo da gravação (equivalente a ``_PendingWrite.deliver``
        + ``_Outbox.wait`` no SDK).
        """
        pending = self._pending
        if pending is None:
            return {
                "table_id": self.table_id,
                "buffered_rows": 0,
                "rows_persisted": len(self._ensure().rows),
                "path": str(LOCAL_ARTIFACTS / f"table_{self.name}.json"),
            }
        rec = self._ensure()
        if pending["mode"] == "replace":
            rec.rows = []
        for i, row in enumerate(pending["rows"]):
            if pending["mode"] == "patch" and pending["row_ids"]:
                rid = pending["row_ids"][i]
                for j, existing in enumerate(rec.rows):
                    if existing.get("row_id") == rid:
                        rec.rows[j] = dict(row)
                        break
                else:
                    rec.rows.append(dict(row, row_id=rid))
            else:
                rec.rows.append(dict(row))
        self._pending = None
        receipt = self._persist()
        self._flushed_at = rec.timestamp
        print(
            f"[qualia_compat] Table flushed: {self.name} "
            f"({receipt['rows_persisted']} rows) -> {receipt['path']}"
        )
        return receipt

    async def save(self, data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Substitui o conteúdo inteiro da tabela (como ``save()`` do SDK)."""
        await self.flush()
        self._pending = {
            "rows": list(data),
            "row_ids": None,
            "mode": "replace",
            "write_id": None,
            "expected_revision": None,
        }
        return await self.flush()

    async def retry(self) -> Dict[str, Any]:
        """Reenvia a gravação pendente sem reconstruir o lote — como no SDK."""
        return await self.flush()

    async def read(self) -> Dict[str, Any]:
        """Lê o estado persistido da tabela local."""
        await self.flush()
        rec = self._ensure()
        return {"table_id": self.table_id, "rows": list(rec.rows)}

def style(fig):
    """Estiliza figura matplotlib (no-op local)."""
    # Aplica estilo básico se for matplotlib
    try:
        import matplotlib.pyplot as plt
        fig.patch.set_facecolor('white')
        for ax in fig.get_axes():
            ax.grid(True, alpha=0.3)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
    except Exception:
        pass
    return fig

def save_figure(fig, path: str, dpi: int = 160):
    """Salva figura localmente (substitui qualia.save_figure)."""
    try:
        import matplotlib.pyplot as plt
        fig.savefig(path, dpi=dpi, bbox_inches='tight', facecolor='white')
        print(f"[qualia_compat] Figure saved: {path}")
    except Exception as e:
        print(f"[qualia_compat] Failed to save figure: {e}")

# Mock para compatibilidade
__all__ = [
    "add_evidence",
    "table", 
    "style",
    "save_figure",
    "colors",
    "Client",
    "connect",
    "local",
    "annotations",
    "extract_patches",
    "retina",
    "schema",
    "specification",
    "transport",
    "validation",
]

# Mocks para atributos acessados no código
class _Mock:
    def __getattr__(self, name):
        return lambda *args, **kwargs: None

Client = _Mock()
connect = lambda *a, **k: None
local = _Mock()
annotations = _Mock()
extract_patches = lambda *a, **k: None
retina = _Mock()
schema = _Mock()
specification = _Mock()
transport = _Mock()
validation = _Mock()

# Auto-patch ao importar
import sys
if 'qualia' in sys.modules:
    # Se qualia já foi importado, faz monkey-patch
    real_qualia = sys.modules['qualia']
    for attr in __all__:
        if hasattr(real_qualia, attr):
            continue
        setattr(real_qualia, attr, globals().get(attr, _Mock()))
else:
    # Injeta no sys.modules para import qualia funcionar
    sys.modules['qualia'] = sys.modules[__name__]

print("[qualia_compat] Loaded — Qualia API mocked for local execution")