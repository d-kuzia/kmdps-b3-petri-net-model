from math import inf
from random import Random


class Place:
    def __init__(self, name, mark=0):
        self.name = name
        self.mark = mark

    def __repr__(self):
        return f'{self.name}={self.mark}'


class Transition:
    def __init__(self, name, inputs=(), outputs=(), inhibitors=(), tests=(),
                 delay=lambda: 0., priority=0, probability=1.,
                 on_enter=None, on_exit=None):
        self.name = name
        self.inputs = list(inputs)
        self.outputs = list(outputs)
        self.inhibitors = list(inhibitors)
        self.tests = list(tests)
        self.delay = delay
        self.priority = priority
        self.probability = probability
        self.on_enter = on_enter
        self.on_exit = on_exit
        self.exits = []

    def enabled(self):
        return (all(p.mark >= k for p, k in self.inputs)
                and all(p.mark >= k for p, k in self.tests)
                and all(p.mark < k for p, k in self.inhibitors))

    def next_exit(self):
        return min(self.exits, default=inf)

    def __repr__(self):
        return self.name


class PetriNet:
    def __init__(self, places, transitions, conflict_rng=None):
        self.places = {p.name: p for p in places}
        self.transitions = list(transitions)
        self.rng = conflict_rng or Random(0)
        self.t = 0.
        self.trace = None

    def __getitem__(self, name):
        return self.places[name].mark

    def next_event(self):
        return min(tr.next_exit() for tr in self.transitions)

    def release(self, tr):
        tr.exits.remove(self.t)
        for place, k in tr.outputs:
            place.mark += k
        if tr.on_exit:
            tr.on_exit()
        if self.trace:
            self.trace('exit', tr, self)

    def outputs_phase(self):
        for tr in self.transitions:
            while self.t in tr.exits:
                self.release(tr)

    def choose(self):
        best, candidates = None, []
        for tr in self.transitions:
            if tr.enabled():
                if best is None or tr.priority > best:
                    best, candidates = tr.priority, [tr]
                elif tr.priority == best:
                    candidates.append(tr)
        if len(candidates) <= 1:
            return candidates[0] if candidates else None
        point = self.rng.random() * sum(tr.probability for tr in candidates)
        for tr in candidates:
            point -= tr.probability
            if point < 0:
                return tr
        return candidates[-1]

    def fire(self, tr):
        for place, k in tr.inputs:
            place.mark -= k
        if tr.on_enter:
            tr.on_enter()
        tr.exits.append(self.t + tr.delay())
        if self.trace:
            self.trace('enter', tr, self)
        if self.t in tr.exits:
            self.release(tr)

    def inputs_phase(self):
        while (tr := self.choose()) is not None:
            self.fire(tr)

    def step(self):
        self.outputs_phase()
        self.inputs_phase()
