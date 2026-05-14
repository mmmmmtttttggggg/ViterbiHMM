"""
Viterbi decoding for the splice-site HMM used in Assignment_HMM_and_Viterbi.ipynb.

Run: python viterbi_hmm.py
"""

from __future__ import annotations

import math

import numpy as np

states = {"s": 0, "E": 1, "5": 2, "I": 3, "e": 4}
id2state = {0: "s", 1: "E", 2: "5", 3: "I", 4: "e"}

state_transition_prob = np.array(
    [
        [0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.9, 0.1, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.9, 0.1],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ]
)

emission_nuc_codes = {"A": 0, "C": 1, "G": 2, "T": 3}

emission_probs = np.array(
    [
        [0.00, 0.00, 0.00, 0.00],
        [0.25, 0.25, 0.25, 0.25],
        [0.05, 0.00, 0.95, 0.00],
        [0.40, 0.10, 0.10, 0.40],
        [0.00, 0.00, 0.00, 0.00],
    ]
)

DEFAULT_QUERY = "CTTCATGTGAAAGCAGACGTAAGTCA"


def calculate_prob_for_a_node(
    viterbi_value_matrix: np.ndarray,
    viterbi_trace_matrix: np.ndarray,
    row: int,
    col: int,
    query_sequence: str,
    state_transition_prob: np.ndarray,
    emission_probs: np.ndarray,
    emission_nuc_codes: dict[str, int],
    n_states: int,
) -> tuple[float, int]:
    """Return (best_log_prob, best_previous_state_index) for cell (row, col)."""
    nuc_idx = emission_nuc_codes[query_sequence[col]]
    e = emission_probs[row, nuc_idx]
    log_em = math.log(e) if e > 0 else float("-inf")

    if col == 0:
        t = state_transition_prob[0, row]
        log_t = math.log(t) if t > 0 else float("-inf")
        return log_t + log_em, 0

    best = float("-inf")
    best_prev = 0
    for prev in range(n_states):
        t = state_transition_prob[prev, row]
        if t <= 0:
            continue
        prev_v = viterbi_value_matrix[prev, col - 1]
        if prev_v == float("-inf"):
            continue
        cand = prev_v + math.log(t) + log_em
        if cand > best:
            best = cand
            best_prev = prev
    return best, best_prev


def run_viterbi(
    query_sequence: str,
    state_transition_prob: np.ndarray = state_transition_prob,
    emission_probs: np.ndarray = emission_probs,
    emission_nuc_codes: dict[str, int] = emission_nuc_codes,
) -> tuple[np.ndarray, np.ndarray]:
    n_states = len(states)
    L = len(query_sequence)
    viterbi_value_matrix = np.full((n_states, L), float("-inf"))
    viterbi_trace_matrix = np.zeros((n_states, L), dtype=int)

    for col in range(L):
        for row in range(n_states):
            val, tr = calculate_prob_for_a_node(
                viterbi_value_matrix,
                viterbi_trace_matrix,
                row,
                col,
                query_sequence,
                state_transition_prob,
                emission_probs,
                emission_nuc_codes,
                n_states,
            )
            viterbi_value_matrix[row, col] = val
            viterbi_trace_matrix[row, col] = tr
    return viterbi_value_matrix, viterbi_trace_matrix


def trace_viterbi_path(
    viterbi_value_matrix: np.ndarray,
    viterbi_trace_matrix: np.ndarray,
    state_transition_prob: np.ndarray,
) -> tuple[list[int], float]:
    """Decode best path; total score includes final transition into end state `e`."""
    n_states, L = viterbi_value_matrix.shape
    last_col = L - 1
    end_state = states["e"]
    end_scores = np.full(n_states, float("-inf"))
    for k in range(n_states):
        te = state_transition_prob[k, end_state]
        if te > 0 and viterbi_value_matrix[k, last_col] > float("-inf"):
            end_scores[k] = viterbi_value_matrix[k, last_col] + math.log(te)
    best_last = int(np.argmax(end_scores))

    path_indices = [0] * L
    j = best_last
    for t in range(L - 1, -1, -1):
        path_indices[t] = j
        if t > 0:
            j = int(viterbi_trace_matrix[j, t])
    return path_indices, float(end_scores[best_last])


def main() -> None:
    query_sequence = DEFAULT_QUERY
    vm, tm = run_viterbi(query_sequence)
    path_idx, score = trace_viterbi_path(vm, tm, state_transition_prob)
    path_str = "".join(id2state[i] for i in path_idx)
    print("Best log-probability (with I→e):", score)
    print("Viterbi path:", path_str)


if __name__ == "__main__":
    main()
