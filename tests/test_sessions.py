"""Comprobar las importaciones, el selector de modo y la procedencia de las tablas sin ejecutar un notebook."""
import ast
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src import kernels
from src.common import write_table
from src.run import NotebookSelectionError, set_mode
from src.sessions import begin_lab, finish_lab
from src.studies import write_summary


class Ejecucion(unittest.TestCase):
    def test_importaciones_kernels_lab_06(self):
        ruta = Path(__file__).resolve().parents[1] / "notebooks" / "06_quantum_kernels.ipynb"
        notebook = json.loads(ruta.read_text(encoding="utf-8"))
        nombres = set()
        for celda in notebook["cells"]:
            if celda["cell_type"] != "code":
                continue
            for nodo in ast.walk(ast.parse("".join(celda["source"]))):
                if isinstance(nodo, ast.ImportFrom) and nodo.module == "src.kernels":
                    nombres.update(nombre.name for nombre in nodo.names)
        self.assertTrue(nombres, "El lab 06 no importa funciones de src.kernels")
        faltantes = sorted(nombres.difference(vars(kernels)))
        self.assertFalse(faltantes, f"El lab 06 importa nombres que faltan en src.kernels: {faltantes}")

    def test_selector(self):
        ejemplo = """texto = "MODO = 'full'"
MODO  = 'full'  # selección de clase
def ejemplo():
    MODO = "full"
"""
        nuevo = set_mode(ejemplo, "workshop", "laboratorio")
        self.assertEqual(nuevo, ejemplo.replace("= 'full'  #", "= 'workshop'  #"))
        with self.assertRaises(NotebookSelectionError):
            set_mode(ejemplo + "MODO = 'full'", "workshop", "laboratorio")

    @patch.dict("src.sessions._active", clear=True)
    def test_cambio_de_modo_y_estudio_interrumpido(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            replicas = out / "replicas"
            replicas.mkdir()

            def registro(folder):
                return json.loads((folder / "ejecucion.json").read_text(encoding="utf-8"))

            def corridas(semillas):
                return [dict(seed=s, x=1, series="A", value=s, seconds=1, cost=1) for s in semillas]

            primeras = [42, 73, 101, 137, 181]
            begin_lab(out, dict(modo="full", semillas_estudio=primeras))
            write_table(replicas, "runs", corridas(primeras))
            write_summary(replicas, primeras)
            finish_lab(out)
            anterior = registro(replicas)
            self.assertEqual(anterior, registro(out))

            clase = primeras[:2]
            begin_lab(out, dict(modo="workshop", semillas_estudio=clase))
            self.assertEqual(registro(out)["estado"], "en_curso")
            self.assertEqual(registro(replicas), anterior)
            self.assertNotEqual(registro(out)["id_ejecucion"], anterior["id_ejecucion"])
            with self.assertRaises(RuntimeError):
                finish_lab(out)
            write_table(replicas, "runs", corridas(clase))
            with self.assertRaises(RuntimeError):
                finish_lab(out)
            write_summary(replicas, clase)
            finish_lab(out)
            self.assertEqual(registro(out)["estado"], "completa")
            self.assertEqual(registro(out), registro(replicas))
