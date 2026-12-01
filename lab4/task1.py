import math
import random
import time


class FunRand:
    @staticmethod
    def exp(time_mean, rng=random):
        a = 0.0
        while a == 0.0:
            a = rng.random()
        return -time_mean * math.log(a)


class Element:
    def __init__(self, delay_mean, name):
        self.name = name
        self.delay_mean = delay_mean
        self.tnext = math.inf   
        self.tcurr = 0.0
        self.quantity = 0
        self.next_element = None  

    def get_delay(self):
        return FunRand.exp(self.delay_mean)

    def in_act(self):
        pass

    def out_act(self):
        self.quantity += 1

    def do_statistics(self, delta):
        pass


class Create(Element):
    def __init__(self, delay_mean, name="CREATE", seed=12345):
        super().__init__(delay_mean, name)
        self.tnext = 0.0
        self.rng = random.Random(seed)

    def get_delay(self):
        return FunRand.exp(self.delay_mean, self.rng)

    def out_act(self):
        super().out_act()
        self.tnext = self.tcurr + self.get_delay()
        self.next_element.in_act()


class Process(Element):
    def __init__(self, delay_mean, name):
        super().__init__(delay_mean, name)
        self.state = 0
        self.queue = 0
        self.mean_queue = 0.0
        self.mean_load = 0.0

    def in_act(self):
        if self.state == 0:
            self.state = 1
            self.tnext = self.tcurr + self.get_delay()
        else:
            self.queue += 1

    def out_act(self):
        super().out_act()
        self.tnext = math.inf
        self.state = 0
        if self.queue > 0:
            self.queue -= 1
            self.state = 1
            self.tnext = self.tcurr + self.get_delay()
        self.send()

    def send(self):
        if self.next_element is not None:
            self.next_element.in_act()

    def do_statistics(self, delta):
        self.mean_queue += self.queue * delta
        self.mean_load += self.state * delta


class Model:
    def __init__(self, elements):
        self.elements = elements
        self.tcurr = 0.0
        self.tnext = 0.0
        self.events = 0            

    def simulate(self, time_mod):
        while self.tcurr < time_mod:
            next_el = min(self.elements, key=lambda e: e.tnext)
            self.tnext = next_el.tnext

            for e in self.elements:
                e.do_statistics(self.tnext - self.tcurr)

            self.tcurr = self.tnext
            for e in self.elements:
                e.tcurr = self.tcurr

            next_el.out_act()
            self.events += 1
            for e in self.elements:
                if e.tnext == self.tcurr:
                    e.out_act()
                    self.events += 1


# модель з N послідовних СМО
def build_sequential(n, d_create, d_process):
    c = Create(d_create)
    processes = [Process(d_process, f"СМО{i + 1}") for i in range(n)]
    c.next_element = processes[0]
    for i in range(n - 1):
        processes[i].next_element = processes[i + 1]
    processes[-1].next_element = None           
    return Model([c] + processes)


def run_experiments(build, sizes, time_mod, d_create, title, **kwargs):
    print(f"\n--{title}--")
    print(f"Час моделювання time_Mod = {time_mod}, інтервал надходження = {d_create}\n")
    print(f"{'N':>6}{'подій':>10}{'v = подій/timeMod':>19}{'час, с':>9}")
    rows = []
    for n in sizes:
        random.seed(1)
        model = build(n, d_create=d_create, **kwargs)
        t0 = time.perf_counter()
        model.simulate(time_mod)
        elapsed = time.perf_counter() - t0

        v = model.events / time_mod  # інтенсивність подій
        rows.append((n, model.events, v, elapsed))
        print(f"{n:>6}{model.events:>10}{v:>19.1f}{elapsed:>9.2f}")
    return rows


def plot(series, path, title):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("!!! графік не побудовано, matplotlib не встановлено")
        return
    plt.figure(figsize=(8, 5))
    for label, rows, marker in series:
        ns = [r[0] for r in rows]
        ts = [r[3] for r in rows]
        plt.plot(ns, ts, marker=marker, label=label)
    plt.xlabel("Складність моделі N (кількість СМО; подій N + 1)")
    plt.ylabel("Час виконання, с")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    print(f"\nГрафік збережено у файл {path}")


if __name__ == "__main__":
    SIZES = list(range(100, 1001, 100))
    TIME_MOD = 100.0             
    D_CREATE = 1.0                     
    D_PROCESS = 0.02                   
    # Час обслуговування малий, щоб вимога проходила всю мережу значно швидше,
    # ніж закінчується моделювання: тоді працюють усі N СМО і v ≈ λ(N + 1).

    rows = run_experiments(build_sequential, SIZES, TIME_MOD, D_CREATE, 
                           title = "Послідовна мережа з N СМО",
                           d_process = D_PROCESS)

    plot([("експеримент: послідовна мережа", rows, "o")], "complexity_sequential.png", "Складність алгоритму імітації (послідовна мережа)")