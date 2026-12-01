import random
from task1 import Create, Process, Model, run_experiments, plot


# PROCESS з розгалуженням маршруту
class BranchProcess(Process):
    def __init__(self, delay_mean, name):
        super().__init__(delay_mean, name)
        self.routes = []     # можливі наступні елементи (None - вихід з мережі)

    def send(self):
        """Вибір маршруту з рівними ймовірностями: O(m) операцій."""
        nxt = self.routes[int(random.random() * len(self.routes))]
        if nxt is not None:
            nxt.in_act()


def build_branched(n, d_create, d_process, m):
    c = Create(d_create)
    processes = [BranchProcess(d_process, f"СМО{i + 1}") for i in range(n)]
    c.next_element = processes[0]
    for i, p in enumerate(processes):
        # m маршрутів: у СМО(i+1) ... СМО(i+m); за межами мережі - вихід (None)
        p.routes = [processes[i + j] if i + j < n else None for j in range(1, m + 1)]
    return Model([c] + processes)


if __name__ == "__main__":
    SIZES = list(range(100, 1001, 100))   # N = 100, 200, ..., 1000
    TIME_MOD = 100.0
    D_CREATE = 1.0                        # λ = 1
    D_PROCESS = 0.02

    results = {}
    for m in (1, 2, 3):
        results[m] = run_experiments(
            build_branched, SIZES, TIME_MOD, D_CREATE,
            title=f"Мережа з N СМО, розгалуження на m = {m} маршрут(и)"
                  + (" (послідовна)" if m == 1 else ""),
            d_process=D_PROCESS, m=m)

    # Порівняння
    print("\n--Порівняння (N = 1000)--")
    base = results[1][-1]
    print(f"{'m':>3}{'подій':>10}{'подій / подій(m=1)':>20}{'час, с':>9}{'час / час(m=1)':>16}")
    for m, rows in results.items():
        r = rows[-1]
        print(f"{m:>3}{r[1]:>10}{r[1] / base[1]:>20.3f}{r[3]:>9.2f}{r[3] / base[3]:>16.3f}")

    plot([("послідовна (m = 1)", results[1], "o"),
          ("розгалуження m = 2", results[2], "s"),
          ("розгалуження m = 3", results[3], "^")],
         "complexity_branched.png", "Вплив розгалуження маршрутів на складність")