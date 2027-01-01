"""Contrastar las tablas de resultados sin volver a entrenar los modelos."""
import csv
import json
import unittest
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import mean, stdev


RESULTS = Path(__file__).resolve().parents[1] / "results"


def registro(carpeta):
    return json.loads((carpeta / "ejecucion.json").read_text(encoding="utf-8"))


def filas(carpeta, nombre):
    with (carpeta / "replicas" / nombre).open(encoding="utf-8", newline="") as archivo:
        yield from csv.DictReader(archivo)


class Resultados(unittest.TestCase):
    def test_registros(self):
        for lab in range(1, 10):
            with self.subTest(laboratorio=lab):
                carpeta = RESULTS / f"lab_{lab:02}"
                info = registro(carpeta)
                self.assertEqual(info.get("estado"), "completa")
                self.assertTrue(info.get("id_ejecucion"), "Falta el identificador de ejecución")
                self.assertEqual(info, registro(carpeta / "replicas"))
                for nombre in ("runs", "summary"):
                    contenido = (carpeta / "replicas" / f"{nombre}.csv").read_bytes()
                    self.assertEqual(info["tablas"][nombre], sha256(contenido).hexdigest(), nombre)
                self.assertIn(info["modo"], ("workshop", "full"))
                semillas = info["semillas_estudio"]
                self.assertEqual(len(semillas), 2 if info["modo"] == "workshop" else 5)
                self.assertEqual(len(set(semillas)), len(semillas), "Semillas repetidas")

    def test_resumenes_01_a_08(self):
        for lab in range(1, 9):
            with self.subTest(laboratorio=lab):
                carpeta = RESULTS / f"lab_{lab:02}"
                info = registro(carpeta)
                grupos = defaultdict(dict)
                for fila in filas(carpeta, "runs.csv"):
                    clave = (float(fila["x"]), fila["series"])
                    semilla = int(fila["seed"])
                    self.assertNotIn(semilla, grupos[clave], f"Réplica duplicada en {clave}")
                    grupos[clave][semilla] = float(fila["value"])

                self.assertTrue(grupos, "runs.csv está vacío")
                niveles = {x for x, _ in grupos}
                series = {nombre for _, nombre in grupos}
                self.assertCountEqual(grupos, product(niveles, series))
                for fila in filas(carpeta, "summary.csv"):
                    clave = (float(fila["x"]), fila["series"])
                    self.assertIn(clave, grupos, "Resumen duplicado o sin réplicas")
                    replicas = grupos.pop(clave)
                    self.assertCountEqual(replicas, info["semillas_estudio"], str(clave))
                    self.assertEqual(int(fila["n"]), len(replicas), str(clave))
                    self.assertAlmostEqual(float(fila["mean"]), mean(replicas.values()), msg=str(clave))
                    self.assertAlmostEqual(float(fila["sd"]), stdev(replicas.values()), msg=str(clave))
                self.assertFalse(grupos, f"Faltan resúmenes para {list(grupos)[:5]}")

    def test_predicciones_06(self):
        carpeta = RESULTS / "lab_06"
        errores = defaultdict(Counter)
        ejemplos = defaultdict(dict)
        with (carpeta / "dia2_predicciones.csv").open(encoding="utf-8") as archivo:
            for fila in csv.DictReader(archivo):
                clave = int(fila["seed"]), fila["modelo"]
                indice = int(fila["id_ejemplo"])
                self.assertNotIn(indice, ejemplos[clave])
                real, prediccion = int(fila["real"]), int(fila["prediccion"])
                ejemplos[clave][indice] = real
                errores[clave][real, prediccion] += 1
        for semilla in registro(carpeta)["semillas_estudio"]:
            grupos = [valores for (s, _), valores in ejemplos.items() if s == semilla]
            self.assertEqual(len(grupos), 7)
            self.assertEqual(len(grupos[0]), 40)
            self.assertTrue(all(g == grupos[0] for g in grupos))
        with (carpeta / "dia2_metricas.csv").open(encoding="utf-8") as archivo:
            for fila in csv.DictReader(archivo):
                clave = int(fila["seed"]), fila["modelo"]
                conteos = errores.pop(clave)
                for par, columna in zip(product((0, 1), repeat=2), ("vn", "fp", "fn", "vp")):
                    self.assertEqual(conteos[par], int(fila[columna]), (clave, columna))
        self.assertFalse(errores)

    def test_episodios_y_resumen_09(self):
        carpeta = RESULTS / "lab_09"
        info = registro(carpeta)
        config = info["actor_critic"]
        semillas = info["semillas_estudio"]
        cortes = config["budgets"]
        escenarios = {"validación": config["validation"], "prueba": config["test"]}
        self.assertTrue(set(config["validation"]).isdisjoint(config["test"]))
        actores = ("Lineal", "MLP", "PQC puro", "Híbrido")
        ventana = info["cortes_estables"]

        def clave(fila):
            return fila["series"], int(fila["seed"]), int(fila["x"]), fila["split"]

        episodios = defaultdict(dict)
        for fila in filas(carpeta, "episodes.csv"):
            grupo = episodios[clave(fila)]
            escenario = int(fila["scenario"])
            self.assertNotIn(escenario, grupo, f"Episodio duplicado en {clave(fila)}")
            grupo[escenario] = int(fila["reward"])

        retornos = {}
        for fila in filas(carpeta, "runs.csv"):
            k = clave(fila)
            self.assertIn(k, episodios, "Evaluación duplicada o sin episodios")
            grupo = episodios.pop(k)
            self.assertCountEqual(grupo, escenarios[k[-1]], str(k))
            retornos[k] = mean(grupo.values())
            self.assertAlmostEqual(float(fila["value"]), retornos[k], msg=str(k))
        self.assertFalse(episodios, "Hay episodios sin evaluación en runs.csv")
        esperados = list(product(actores, semillas, cortes, ["validación"]))
        esperados.extend(product(actores, semillas, [cortes[-1]], ["prueba"]))
        self.assertCountEqual(retornos, esperados)

        from src.studies.control import load_actor

        ruta = carpeta / "replicas" / "checkpoints_ppo.pt"
        for actor, semilla in product(actores, semillas):
            modelo, datos = load_actor(ruta, actor, semilla)
            self.assertFalse(modelo.training)
            self.assertEqual(datos["test"], escenarios["prueba"])
            self.assertEqual(datos["budget"], cortes[-1])
            self.assertEqual(len(datos["test_returns"]), len(datos["test"]))
            self.assertAlmostEqual(mean(datos["test_returns"]), retornos[actor, semilla, cortes[-1], "prueba"])

        resumen = list(filas(carpeta, "summary.csv"))
        self.assertCountEqual([r["Actor"] for r in resumen], actores)
        for fila in resumen:
            actor = fila["Actor"]
            pruebas = []
            cumplen = 0
            for semilla in semillas:
                prueba = retornos[actor, semilla, cortes[-1], "prueba"]
                pruebas.append(prueba)
                cola = [retornos[actor, semilla, x, "validación"] for x in cortes[-ventana:]]
                cumplen += min(prueba, *cola) > info["objetivo"]
            self.assertEqual(int(fila["Total"]), len(pruebas), actor)
            self.assertEqual(int(fila["Cumplen"]), cumplen, actor)
            self.assertAlmostEqual(float(fila["Prueba media"]), mean(pruebas), msg=actor)
            self.assertAlmostEqual(float(fila["Desv."]), stdev(pruebas), msg=actor)


if __name__ == "__main__":
    unittest.main()
