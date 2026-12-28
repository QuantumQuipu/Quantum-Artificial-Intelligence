"""Repetir los estudios parametrizados en cada notebook."""
import csv
from importlib import import_module
import math
from statistics import mean, stdev


def repeat(lab, parameters, out):
    """Calcular y validar una fila por semilla, serie y valor de la variable."""
    module = ("foundations", "qml", "qai")[(int(lab)-1)//3]
    out.mkdir(exist_ok=True, parents=True)
    import_module("." + module, __package__).run(lab, parameters, out)
    return write_summary(out, parameters["seeds"])


def summarize(path, seeds):
    """La unidad de réplica es una semilla, no un paso ni un episodio."""
    groups = {}
    with (path/"runs.csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = float(row["x"]), row["series"]
            replicas = groups.setdefault(key, {})
            seed = int(row["seed"])
            sample = tuple(float(row[k]) for k in ("value", "seconds", "cost"))
            if seed in replicas or not all(map(math.isfinite, (*sample, key[0]))) or min(sample[1:]) < 0:
                raise ValueError(f"Fila inválida o repetida en {key}, semilla {seed}.")
            replicas[seed] = sample
    if not groups or len(groups) != len({x for x,_ in groups}) * len({s for _,s in groups}):
        raise ValueError("Faltan combinaciones de valores y series.")
    result = []
    for (x, name), group in sorted(groups.items(), key=lambda item: item[0][0]):
        if set(group) != set(seeds) or len(group) != len(seeds) or len(group) < 2:
            raise ValueError(f"Semillas incompletas en {name} para {x}.")
        values, seconds, cost = zip(*(group[s] for s in seeds))
        result.append(dict(x=x, series=name, n=len(values), mean=mean(values), sd=stdev(values),
                           seconds_mean=mean(seconds), cost_mean=mean(cost)))
    return result


def write_summary(out, seeds):
    data = summarize(out, seeds)
    with (out/"summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)
    return data


def late_gain(history, patience):
    """Mejora del mínimo de validación en la última ventana de épocas."""
    values = [row["loss_val"] for row in history]
    tail = min(patience, max(1, len(values) // 2))
    return min(values[:-tail]) - min(values)
