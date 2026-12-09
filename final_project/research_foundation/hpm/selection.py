"""HPM structured candidate selection (E-V9).

Each joint j has K candidates with a unary score U[j, k] (log-softmax of the network's site scores).
For each edge (a, b) of a body tree a pair score P_e[k_a, k_b] is computed by a pair model.  The chosen
skeleton maximises  sum_j U[j, k_j] + lam * sum_e P_e[k_a, k_b]  exactly by max-sum dynamic programming
on the tree (no loops, so no approximation).  This is the classic pictorial-structures inference
(Felzenszwalb & Huttenlocher 2005); what is new in HPM is only the pair evidence fed into it.
"""
import numpy as np
import torch

# COCO upper body order used by HPM-Pose: 0 l_sh 1 r_sh 2 l_el 3 r_el 4 l_wr 5 r_wr 6 l_hip 7 r_hip
TREE = [(0, 1), (0, 2), (2, 4), (1, 3), (3, 5), (0, 6), (1, 7)]   # (parent, child); root 0; hip-hip dropped (cycle)


def tree_dp(U, P, lam):
    """U (J,K) unary; P dict edge_index -> (K,K) [parent_k, child_k]; returns chosen index per joint."""
    J, K = U.shape
    children = {j: [] for j in range(J)}
    for e, (a, b) in enumerate(TREE):
        children[a].append((e, b))
    msg_best = {}

    def up(j):
        score = U[j].copy()
        for e, c in children[j]:
            cs = up(c)                                              # (K,) best subtree score for each child k
            tot = lam * P[e] + cs[None, :]                          # (K_parent, K_child)
            msg_best[(e, c)] = tot.argmax(1)
            score += tot.max(1)
        return score

    root = up(0)
    pick = np.zeros(J, int)
    pick[0] = int(root.argmax())

    def down(j):
        for e, c in children[j]:
            pick[c] = int(msg_best[(e, c)][pick[j]])
            down(c)
    down(0)
    return pick
