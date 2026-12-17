import BentoTuneSinkhornDp.Finite

namespace BentoTuneSinkhornDp

def rankMean (n : Nat) (s : Rat) := if n = 0 then 0 else s / n

-- Positive total implies at least one rank. Empty sums vanish.
theorem dp_token_weighted_allreduce_exact {w : Nat} (n : Fin w → Nat)
    (s : Vec w) (empty : ∀ r, n r = 0 → s r = 0)
    (total : 0 < sum (fun r => (n r : Rat))) :
    0 < w ∧ (1 / sum (fun r => (n r : Rat))) *
      sum (fun r => n r * rankMean (n r) (s r)) =
      (1 / sum (fun r => (n r : Rat))) * sum s := by
  constructor
  · cases w with
    | zero => simp [sum] at total
    | succ => omega
  congr 1
  apply sum_eq
  intro r
  by_cases h : n r = 0
  · simp [h, empty r h]
  rw [rankMean, ite_eq_right h, Rat.mul_comm, Rat.div_mul_cancel (by simp [h])]

theorem resident_cache_disjoint {R L : Nat} (split : R ≤ L) :
    (∀ l : Nat, (l < L ↔ l < R ∨ R ≤ l ∧ l < L) ∧
      ¬ (l < R ∧ (R ≤ l ∧ l < L))) ∧
    (∀ l : Nat, l % 2 < 2 ∧ l % 2 ≠ (l + 1) % 2) := by
  constructor <;> intro l <;> omega

end BentoTuneSinkhornDp
