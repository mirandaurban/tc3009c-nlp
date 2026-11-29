import sys
from pathlib import Path

# Permite importar `src.*` desde la raíz del repositorio sin instalar el paquete.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
