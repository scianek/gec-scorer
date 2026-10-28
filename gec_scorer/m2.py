"""Pure-Python implementation of the NUS MaxMatch (M2) scorer.

The scorer builds an edit lattice from the Levenshtein alignment of a source
sentence and a system hypothesis, adds transitive arcs and finds the edit
sequence that maximizes agreement with the gold edits. When a sentence has
several annotators, each annotation set is scored and the one giving the best
cumulative F-beta is kept.

This is a Python port of the reference scorer by Dahlmeier and Ng (2012),
keeping the official counts bit-for-bit identical.

Adapted from the NUS M2 scorer (https://github.com/nusnlp/m2scorer), mainly
`scripts/levenshtein.py`: the lattice, the transitive arcs, the edge
weighting and the match search follow it function for function. That scorer is
GPL-3.0-or-later. Modified in 2026. See THIRD_PARTY_NOTICES.md.
"""

from __future__ import annotations

import heapq
import math
import sys
from collections import deque
from collections.abc import Sequence
from copy import deepcopy

from .io import GoldEdits
from .result import Counts

# An edit is (kind, start, end, original, correction, unchanged_words).
Edit = tuple[str, int, int, str, str, int]
Vertex = tuple[int, int]
Edge = tuple[Vertex, Vertex]
EditMap = dict[Edge, Edit]
DistanceMap = dict[Edge, float]

_EPSILON = 0.001


def _levenshtein_matrix(
    first: Sequence[str],
    second: Sequence[str],
    cost_ins: int = 1,
    cost_del: int = 1,
    cost_sub: int = 2,
) -> tuple[list[list[int]], dict[Vertex, list[tuple[Vertex, Edit]]]]:
    """Compute an edit lattice for the two token sequences.

    Substitutions keep an explicit arc for both the substitution and the
    deletion/insertion pair, which is what makes partial edits recoverable.
    Every insertion on the top row starts at offset 0, as in the reference
    scorer, so a run of leading insertions merges into `A 0 0`.
    """
    first_len = len(first) + 1
    second_len = len(second) + 1

    distance = [[0] * second_len for _ in range(first_len)]
    backpointers: dict[Vertex, list[tuple[Vertex, Edit]]] = {}

    for i in range(1, first_len):
        distance[i][0] = i
        backpointers[(i, 0)] = [((i - 1, 0), ("del", i - 1, i, first[i - 1], "", 0))]
    for j in range(1, second_len):
        distance[0][j] = j
        backpointers[(0, j)] = [((0, j - 1), ("ins", 0, 0, "", second[j - 1], 0))]

    for i in range(1, first_len):
        for j in range(1, second_len):
            deletion = distance[i - 1][j] + cost_del
            insertion = distance[i][j - 1] + cost_ins
            if first[i - 1] == second[j - 1]:
                substitution = distance[i - 1][j - 1]
            else:
                substitution = distance[i - 1][j - 1] + cost_sub

            best = min(substitution, deletion, insertion)
            if substitution == best:
                distance[i][j] = substitution
                if first[i - 1] != second[j - 1]:
                    edit: Edit = (
                        "sub",
                        i - 1,
                        i,
                        first[i - 1],
                        second[j - 1],
                        0,
                    )
                else:
                    edit = ("noop", i - 1, i, first[i - 1], second[j - 1], 1)
                backpointers.setdefault((i, j), []).append(((i - 1, j - 1), edit))
            if deletion == best:
                distance[i][j] = deletion
                edit = ("del", i - 1, i, first[i - 1], "", 0)
                backpointers.setdefault((i, j), []).append(((i - 1, j), edit))
            if insertion == best:
                distance[i][j] = insertion
                edit = ("ins", i, i, "", second[j - 1], 0)
                backpointers.setdefault((i, j), []).append(((i, j - 1), edit))

    return distance, backpointers


def _edit_graph(
    matrix: Sequence[Sequence[float]],
    backpointers: dict[Vertex, list[tuple[Vertex, Edit]]],
) -> tuple[list[Vertex], list[Edge], DistanceMap, EditMap]:
    """Walk the backpointers from the bottom-right cell to build the graph."""
    vertices: list[Vertex] = []
    edges: list[Edge] = []
    distances: DistanceMap = {}
    edits: EditMap = {}

    seen: set[Vertex] = set()
    start = (len(matrix) - 1, len(matrix[0]) - 1)
    queue = deque([start])
    queued = {start}
    while queue:
        vertex = queue.popleft()
        queued.discard(vertex)
        if vertex in seen:
            continue
        seen.add(vertex)
        vertices.append(vertex)

        for previous, edit in backpointers.get(vertex, ()):
            edge = (previous, vertex)
            edges.append(edge)
            distances[edge] = 1
            edits[edge] = edit
            if previous not in seen and previous not in queued:
                queue.append(previous)
                queued.add(previous)

    return vertices, edges, distances, edits


def _merge_graph(
    vertices1: list[Vertex],
    vertices2: list[Vertex],
    edges1: list[Edge],
    edges2: list[Edge],
    distances1: DistanceMap,
    distances2: DistanceMap,
    edits1: EditMap,
    edits2: EditMap,
) -> tuple[list[Vertex], list[Edge], DistanceMap, EditMap]:
    """Combine the lattices built with substitution costs 1 and 2."""
    vertices = list(vertices1)
    for vertex in vertices2:
        if vertex not in vertices:
            vertices.append(vertex)
    vertices = sorted(vertices)

    # m2scorer 3.2 has this bug; edge order affects matching.
    edges = list(edges1)
    for edge in edges2:
        if edge not in vertices:
            edges.append(edge)
    edges = sorted(edges)

    distances = deepcopy(distances1)
    for edge, distance in distances2.items():
        if edge not in distances:
            distances[edge] = distance
        elif distances[edge] != distance:
            print("WARNING: merge_graph: distance does not match!", file=sys.stderr)
            distances[edge] = min(distances[edge], distance)

    edit_map = deepcopy(edits1)
    for edge, edit in edits2.items():
        if edge not in edit_map:
            edit_map[edge] = edit
        elif edit_map[edge] != edit:
            print("WARNING: merge_graph: edit does not match!", file=sys.stderr)

    return vertices, edges, distances, edit_map


def _merge_edits(first: Edit, second: Edit, joiner: str = " ") -> Edit:
    """Collapse two adjacent edits into a single span."""
    kind1, start1, _, orig1, cor1, unchanged1 = first
    kind2, _, end2, orig2, cor2, unchanged2 = second

    if kind1 == "ins":
        if kind2 == "ins":
            return (
                "ins",
                start1,
                end2,
                "",
                cor1 + joiner + cor2,
                unchanged1 + unchanged2,
            )
        if kind2 == "del":
            return ("sub", start1, end2, orig2, cor1, unchanged1 + unchanged2)
        return (
            "sub",
            start1,
            end2,
            orig2,
            cor1 + joiner + cor2,
            unchanged1 + unchanged2,
        )

    if kind1 == "del":
        if kind2 == "ins":
            return ("sub", start1, end2, orig1, cor2, unchanged1 + unchanged2)
        if kind2 == "del":
            return (
                "del",
                start1,
                end2,
                orig1 + joiner + orig2,
                "",
                unchanged1 + unchanged2,
            )
        return (
            "sub",
            start1,
            end2,
            orig1 + joiner + orig2,
            cor2,
            unchanged1 + unchanged2,
        )

    if kind1 == "sub":
        if kind2 == "ins":
            return (
                "sub",
                start1,
                end2,
                orig1,
                cor1 + joiner + cor2,
                unchanged1 + unchanged2,
            )
        if kind2 == "del":
            return (
                "sub",
                start1,
                end2,
                orig1 + joiner + orig2,
                cor1,
                unchanged1 + unchanged2,
            )
        return (
            "sub",
            start1,
            end2,
            orig1 + joiner + orig2,
            cor1 + joiner + cor2,
            unchanged1 + unchanged2,
        )

    if kind2 == "ins":
        return (
            "sub",
            start1,
            end2,
            orig1,
            cor1 + joiner + cor2,
            unchanged1 + unchanged2,
        )
    if kind2 == "del":
        return (
            "sub",
            start1,
            end2,
            orig1 + joiner + orig2,
            cor1,
            unchanged1 + unchanged2,
        )
    if kind2 == "sub":
        return (
            "sub",
            start1,
            end2,
            orig1 + joiner + orig2,
            cor1 + joiner + cor2,
            unchanged1 + unchanged2,
        )
    return (
        "noop",
        start1,
        end2,
        orig1 + joiner + orig2,
        cor1 + joiner + cor2,
        unchanged1 + unchanged2,
    )


def _transitive_arcs(
    vertices: list[Vertex],
    edges: list[Edge],
    distances: DistanceMap,
    edits: EditMap,
    max_unchanged_words: int = 2,
) -> tuple[list[Vertex], list[Edge], DistanceMap, EditMap]:
    """Add shortcut arcs across short unchanged spans."""
    outgoing: dict[Vertex, list[Vertex]] = {vertex: [] for vertex in vertices}
    incoming: dict[Vertex, list[Vertex]] = {vertex: [] for vertex in vertices}
    for start, end in edits:
        outgoing[start].append(end)
        incoming[end].append(start)

    for vertex in vertices:
        for previous in incoming[vertex]:
            first = edits[(previous, vertex)]
            for following in outgoing[vertex]:
                second = edits[(vertex, following)]
                through = _distance(distances, previous, vertex) + _distance(
                    distances, vertex, following
                )
                if through < _distance(distances, previous, following):
                    merged = _merge_edits(first, second)
                    if merged[-1] <= max_unchanged_words:
                        edges.append((previous, following))
                        distances[(previous, following)] = through
                        edits[(previous, following)] = merged
                        outgoing[previous].append(following)
                        incoming[following].append(previous)

    kept: list[Edge] = []
    for edge in edges:
        edit = edits[edge]
        if edit[0] == "noop" and distances[edge] > 1:
            distances[edge] = float("inf")
            del edits[edge]
        else:
            kept.append(edge)

    return vertices, kept, distances, edits


def _distance(distances: DistanceMap, start: Vertex, end: Vertex) -> float:
    return distances.get((start, end), float("inf"))


def _set_weights(
    edges: list[Edge],
    distances: DistanceMap,
    edits: EditMap,
    gold_edits: list[tuple[int, int, str, list[str], str]],
) -> DistanceMap:
    """Reward edges that reproduce a gold edit and penalise all other edits."""
    weights = deepcopy(distances)
    by_span: dict[tuple[int, int], list[Edge]] = {}
    gold_by_span: dict[tuple[int, int], list[tuple[int, int, str, list[str], str]]] = {}

    for edge in edges:
        edit = edits[edge]
        by_span.setdefault((edit[1], edit[2]), []).append(edge)
        gold_by_span.setdefault((edit[1], edit[2]), [])

    for gold in gold_edits:
        gold_by_span.setdefault((gold[0], gold[1]), []).append(gold)

    for span in sorted(by_span):
        by_span[span] = sorted(by_span[span])

        if span[0] == span[1]:
            # Insertions at the same offset match in order.
            left = 0
            right = len(by_span[span]) - 1
            current = left
            gold_left = 0
            gold_right = len(gold_by_span[span]) - 1

            while left <= right:
                edge = by_span[span][current]
                edit = edits[edge]
                matched = False

                if current == left:
                    candidates = range(gold_left, gold_right + 1)
                else:
                    candidates = reversed(range(gold_left, gold_right + 1))

                for index in candidates:
                    gold = gold_by_span[span][index]
                    if (
                        edit[1] == gold[0]
                        and edit[2] == gold[1]
                        and edit[3] == gold[2]
                        and edit[4] in gold[3]
                    ):
                        matched = True
                        weights[edge] = -len(edges)
                        if current == left:
                            gold_left = index + 1
                        else:
                            gold_right = index - 1
                        break

                if not matched and edit[0] != "noop":
                    weights[edge] += _EPSILON

                if matched:
                    if current == left:
                        left += 1
                        while (
                            left < len(by_span[span])
                            and by_span[span][left][0] != by_span[span][current][1]
                        ):
                            if edits[by_span[span][left]][0] != "noop":
                                weights[by_span[span][left]] += _EPSILON
                            left += 1
                        current = left
                    else:
                        right -= 1
                        while (
                            right >= 0
                            and by_span[span][right][1] != by_span[span][current][0]
                        ):
                            if edits[by_span[span][right]][0] != "noop":
                                weights[by_span[span][right]] += _EPSILON
                            right -= 1
                        current = right
                elif current == left:
                    left += 1
                    current = right
                else:
                    right -= 1
                    current = left
        else:
            for edge in by_span[span]:
                edit = edits[edge]
                matched = any(
                    edit[1] == gold[0]
                    and edit[2] == gold[1]
                    and edit[3] == gold[2]
                    and edit[4] in gold[3]
                    for gold in gold_by_span[span]
                )
                if matched:
                    weights[edge] = -len(edges)
                elif edit[0] != "noop":
                    weights[edge] += _EPSILON

    return weights


def _best_edit_sequence(
    vertices: list[Vertex],
    edges: list[Edge],
    distances: DistanceMap,
    edits: EditMap,
) -> list[tuple[int, int, str, str]]:
    """Shortest path through the lattice with Dijkstra's algorithm."""
    outgoing: dict[Vertex, list[tuple[float, Vertex]]] = {
        vertex: [] for vertex in vertices
    }
    for start, end in edges:
        outgoing[start].append((distances[(start, end)], end))

    best: dict[Vertex, float] = {vertex: float("inf") for vertex in vertices}
    best[(0, 0)] = 0.0
    previous: dict[Vertex, Vertex] = {}

    heap: list[tuple[float, Vertex]] = [(0.0, (0, 0))]
    while heap:
        distance, vertex = heapq.heappop(heap)
        if best[vertex] < distance:
            continue
        best[vertex] = distance
        for edge_cost, following in outgoing[vertex]:
            candidate = best[vertex] + edge_cost
            if best[following] <= candidate:
                continue
            best[following] = candidate
            previous[following] = vertex
            heapq.heappush(heap, (candidate, following))

    vertex = max(vertices)
    sequence: list[tuple[int, int, str, str]] = []
    while vertex in previous:
        parent = previous[vertex]
        edit = edits[(parent, vertex)]
        if edit[0] != "noop":
            sequence.append((edit[1], edit[2], edit[3], edit[4]))
        vertex = parent
    return sequence


def _equals_ignore_whitespace_casing(first: str, second: str) -> bool:
    return first.replace(" ", "").lower() == second.replace(" ", "").lower()


def _match_sequence(
    sequence: list[tuple[int, int, str, str]],
    gold_edits: list[tuple[int, int, str, list[str], str]],
) -> list[tuple[int, int, str, str]]:
    """Match system edits to gold edits, enforcing gold order.

    As in the reference scorer, scanning continues after a match, so one
    system edit can satisfy several identical gold edits.
    """
    matched: list[tuple[int, int, str, str]] = []
    last_index = 0

    for edit in reversed(sequence):
        for index in range(last_index, len(gold_edits)):
            gold = gold_edits[index]
            if (
                edit[0] == gold[0]
                and edit[1] == gold[1]
                and edit[2] == gold[2]
                and edit[3] in gold[3]
            ):
                matched.append(edit)
                last_index = index + 1

    return matched


def evaluate(
    hypotheses: Sequence[str],
    sources: Sequence[str],
    gold_edits: Sequence[GoldEdits],
    max_unchanged_words: int = 2,
    beta: float = 0.5,
    ignore_whitespace_casing: bool = False,
) -> Counts:
    """Score hypotheses against gold M2 annotations.

    Returns the cumulative true positive, false positive and false negative
    edit counts. Empty denominator cases are handled by the caller.
    """
    if not (len(hypotheses) == len(sources) == len(gold_edits)):
        raise ValueError(
            "Hypothesis, source and gold counts differ: "
            f"{len(hypotheses)}, {len(sources)}, {len(gold_edits)}"
        )

    correct = 0
    proposed = 0
    gold_total = 0
    beta_squared = beta * beta

    for hypothesis, source, edit_sets in zip(hypotheses, sources, gold_edits):
        source_tokens = source.split()
        hypothesis_tokens = hypothesis.split()

        matrix1, backpointers1 = _levenshtein_matrix(
            source_tokens, hypothesis_tokens, 1, 1, 1
        )
        matrix2, backpointers2 = _levenshtein_matrix(
            source_tokens, hypothesis_tokens, 1, 1, 2
        )

        vertices1, edges1, distances1, edits1 = _edit_graph(matrix1, backpointers1)
        vertices2, edges2, distances2, edits2 = _edit_graph(matrix2, backpointers2)

        vertices, edges, distances, edits = _merge_graph(
            vertices1,
            vertices2,
            edges1,
            edges2,
            distances1,
            distances2,
            edits1,
            edits2,
        )
        vertices, edges, distances, edits = _transitive_arcs(
            vertices, edges, distances, edits, max_unchanged_words
        )

        best_f = -1.0
        best_correct = 0
        best_proposed = 0
        best_gold = 0
        max_correct = -1.0
        min_proposed = math.inf
        min_gold = math.inf

        for annotation in edit_sets.values():
            gold = [edit for edit in annotation if not _is_noop(edit)]
            if ignore_whitespace_casing:
                gold = [
                    edit
                    for edit in gold
                    if not any(
                        _equals_ignore_whitespace_casing(edit[2], correction)
                        for correction in edit[3]
                    )
                ]
            weights = _set_weights(edges, distances, edits, gold)
            sequence = _best_edit_sequence(vertices, edges, weights, edits)
            if ignore_whitespace_casing:
                sequence = [
                    edit
                    for edit in sequence
                    if not _equals_ignore_whitespace_casing(edit[2], edit[3])
                ]
            matched = _match_sequence(sequence, gold)

            cumulative_correct = correct + len(matched)
            cumulative_proposed = proposed + len(sequence)
            cumulative_gold = gold_total + len(gold)
            f_value = _local_f_beta(
                cumulative_correct, cumulative_proposed, cumulative_gold, beta
            )

            if (
                best_f < f_value
                or (best_f == f_value and max_correct < cumulative_correct)
                or (
                    best_f == f_value
                    and max_correct == cumulative_correct
                    and min_proposed + beta_squared * min_gold
                    > cumulative_proposed + beta_squared * cumulative_gold
                )
            ):
                best_f = f_value
                max_correct = cumulative_correct
                min_proposed = cumulative_proposed
                min_gold = cumulative_gold
                best_correct = len(matched)
                best_proposed = len(sequence)
                best_gold = len(gold)

        correct += best_correct
        proposed += best_proposed
        gold_total += best_gold

    return Counts(tp=correct, fp=proposed - correct, fn=gold_total - correct)


def _is_noop(edit: tuple[int, int, str, list[str], str]) -> bool:
    """Whether a gold edit only marks a sentence as already correct."""
    return edit[4] == "noop" or (edit[0] == -1 and edit[1] == -1)


def _local_f_beta(correct: int, proposed: int, gold: int, beta: float) -> float:
    """F-beta used when picking an annotator, matching the official formula."""
    denominator = beta * beta * gold + proposed
    if denominator == 0:
        return 1.0 if correct == 0 else 0.0
    return (1.0 + beta * beta) * correct / denominator
