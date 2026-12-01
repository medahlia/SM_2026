"""
Комп'ютерний практикум 4. Завдання 1-3.

1. Модель з N послідовно з'єднаних СМО (N - параметр моделі):
       CREATE -> СМО1 -> СМО2 -> ... -> СМОN -> DISPOSE
   Кількість подій у моделі = N + 1 (подія CREATE + подія виходу з кожної СМО).
2. Експериментальна оцінка складності: вимірюємо час виконання алгоритму
   імітації при збільшенні N.
3. Теоретична оцінка складності (лекція 5):  O(v * timeMod * k)
       v       - інтенсивність подій (кількість подій за одиницю модельного часу),
       timeMod - час моделювання,
       k       - максимальна кількість елементарних операцій для обробки однієї події.

Класи ті самі, що й у практикумі 2: FunRand, Element, Create, Process, Model.
Модель додатково рахує кількість оброблених подій.
"""

import math
import random
import time


# ---------------------------------------------------------------------------
# Генератор випадкових величин
# ---------------------------------------------------------------------------
class FunRand:
    @staticmethod
    def exp(time_mean, rng=random):
        """Експоненційний розподіл із середнім time_mean.
        rng - генератор випадкових чисел (за замовчуванням спільний)."""
        a = 0.0
        while a == 0.0:
            a = rng.random()
        return -time_mean * math.log(a)


# ---------------------------------------------------------------------------
# Базовий елемент моделі
# ---------------------------------------------------------------------------
class Element:
    def __init__(self, delay_mean, name):
        self.name = name
        self.delay_mean = delay_mean
        self.tnext = math.inf      # момент наступної події елемента
        self.tcurr = 0.0
        self.quantity = 0
        self.next_element = None   # наступний елемент (None - вихід з моделі)

    def get_delay(self):
        return FunRand.exp(self.delay_mean)

    def in_act(self):
        pass

    def out_act(self):
        self.quantity += 1

    def do_statistics(self, delta):
        pass


# ---------------------------------------------------------------------------
# CREATE - надходження вимог
# ---------------------------------------------------------------------------
class Create(Element):
    def __init__(self, delay_mean, name="CREATE", seed=12345):
        super().__init__(delay_mean, name)
        self.tnext = 0.0
        # Окремий генератор для надходжень: при будь-якому N у мережу надходить
        # однаковий потік вимог, тому експерименти з різними N порівнянні.
        self.rng = random.Random(seed)

    def get_delay(self):
        return FunRand.exp(self.delay_mean, self.rng)

    def out_act(self):
        super().out_act()
        self.tnext = self.tcurr + self.get_delay()
        self.next_element.in_act()


# ---------------------------------------------------------------------------
# PROCESS - одноканальна СМО з необмеженою чергою
# ---------------------------------------------------------------------------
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
        """Передача вимоги далі (у завданні 4 перевизначається для розгалужень)."""
        if self.next_element is not None:
            self.next_element.in_act()

    def do_statistics(self, delta):
        self.mean_queue += self.queue * delta
        self.mean_load += self.state * delta


# ---------------------------------------------------------------------------
# Модель
# ---------------------------------------------------------------------------
class Model:
    def __init__(self, elements):
        self.elements = elements
        self.tcurr = 0.0
        self.tnext = 0.0
        self.events = 0            # кількість оброблених подій

    def simulate(self, time_mod):
        while self.tcurr < time_mod:
            # (1) пошук найближчої події:           N + 1 порівнянь
            next_el = min(self.elements, key=lambda e: e.tnext)
            self.tnext = next_el.tnext
            # (2) збір статистики:                   N + 1 операцій
            for e in self.elements:
                e.do_statistics(self.tnext - self.tcurr)
            # (3) просування часу:                   N + 1 операцій
            self.tcurr = self.tnext
            for e in self.elements:
                e.tcurr = self.tcurr
            # (4) виконання події + пошук одночасних: 1 + (N + 1) операцій
            next_el.out_act()
            self.events += 1
            for e in self.elements:
                if e.tnext == self.tcurr:
                    e.out_act()
                    self.events += 1


# ---------------------------------------------------------------------------
# ЗАВДАННЯ 1: модель з N послідовних СМО
# ---------------------------------------------------------------------------
def build_sequential(n, d_create, d_process):
    c = Create(d_create)
    processes = [Process(d_process, f"СМО{i + 1}") for i in range(n)]
    c.next_element = processes[0]
    for i in range(n - 1):
        processes[i].next_element = processes[i + 1]
    processes[-1].next_element = None            # DISPOSE
    return Model([c] + processes)


# ---------------------------------------------------------------------------
# ЗАВДАННЯ 2-3: серія експериментів + порівняння з теоретичною оцінкою
# ---------------------------------------------------------------------------
def run_experiments(build, sizes, time_mod, d_create, v_theory, title, **kwargs):
    """Для кожного N: будуємо модель, вимірюємо час імітації та кількість подій.
    v_theory(n) - теоретична інтенсивність подій для мережі з n СМО.
    Повертає список рядків результатів."""
    print(f"\n=== {title} ===")
    print(f"Час моделювання timeMod = {time_mod}, інтервал надходження = {d_create}\n")
    print(f"{'N':>6}{'подій':>10}{'v (експ.)':>11}{'v (теор.)':>11}{'час, с':>9}"
          f"{'операцій k*подій':>18}{'нс/операцію':>13}")
    rows = []
    for n in sizes:
        random.seed(1)
        model = build(n, d_create=d_create, **kwargs)
        t0 = time.perf_counter()
        model.simulate(time_mod)
        elapsed = time.perf_counter() - t0

        k = 4 * (n + 1)                          # елементарних операцій на одну подію
        ops = model.events * k                   # теоретична кількість операцій
        v = model.events / time_mod
        rows.append((n, model.events, v, elapsed, ops))
        print(f"{n:>6}{model.events:>10}{v:>11.1f}{v_theory(n):>11.1f}{elapsed:>9.2f}"
              f"{ops:>18.3e}{elapsed / ops * 1e9:>13.2f}")
    return rows


def plot(series, path, title):
    """Графік як у лекції 5: час виконання від складності моделі.
    series = [(підпис, rows, маркер), ...]"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib не встановлено - графік не побудовано")
        return
    plt.figure(figsize=(8, 5))
    for label, rows, marker in series:
        ns = [r[0] for r in rows]
        ts = [r[3] for r in rows]
        plt.plot(ns, ts, marker=marker, label=label)
    # теоретична крива c * N^2, підігнана за останньою точкою першої серії
    rows0 = series[0][1]
    c = rows0[-1][3] / rows0[-1][0] ** 2
    ns = [r[0] for r in rows0]
    plt.plot(ns, [c * n ** 2 for n in ns], "k--", label="теоретична оцінка ~ N²")
    plt.xlabel("Складність моделі N (кількість СМО; подій N + 1)")
    plt.ylabel("Час виконання, с")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    print(f"\nГрафік збережено у файл {path}")


if __name__ == "__main__":
    # Параметри експерименту
    SIZES = list(range(100, 1001, 100))   # N = 100, 200, ..., 1000 (крок 100)
    TIME_MOD = 100.0                      # час моделювання
    D_CREATE = 1.0                        # середній інтервал надходження (λ = 1)
    D_PROCESS = 0.02                      # середній час обслуговування в кожній СМО
    # Час обслуговування малий, щоб вимога проходила всю мережу значно швидше,
    # ніж закінчується моделювання: тоді працюють усі N СМО і v ≈ λ(N + 1).

    rows = run_experiments(build_sequential, SIZES, TIME_MOD, D_CREATE,
                           v_theory=lambda n: (n + 1) / D_CREATE,
                           title="Послідовна мережа з N СМО",
                           d_process=D_PROCESS)

    # Теоретична оцінка (завдання 3)
    print("\nТеоретична оцінка:")
    print("  v       ≈ λ·(N + 1)  - кожна вимога породжує 1 подію CREATE і N подій виходу з СМО")
    print("  k       ≈ 4·(N + 1)  - на кожну подію 4 проходи по всіх елементах моделі")
    print("  O(v · timeMod · k) = O(λ·(N+1) · timeMod · 4·(N+1)) = O(N²)")
    print("Перевірка: час / N² має бути приблизно сталим:")
    for n, ev, v, t, ops in rows:
        print(f"  N = {n:>5}:  час / N² = {t / n ** 2 * 1e6:.3f} мкс")

    plot([("експеримент: послідовна мережа", rows, "o")],
         "complexity_sequential.png", "Складність алгоритму імітації (послідовна мережа)")