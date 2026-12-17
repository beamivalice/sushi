import BentoTuneStq.Finite

namespace BentoTuneStq
variable {M I O : Nat}

def tr (a : Mat I O) : Mat O I := fun j i => a i j
def mm (x : Mat M I) (a : Mat I O) : Mat M O :=
  fun m o => sum fun i => x m i * a i o

private theorem mm_back (g : Mat M O) (x : Mat M I) (a : Mat I O) :
    pair g (mm x a) = pair (mm g (tr a)) x := by
  unfold pair dot mm tr
  apply congrArg sum
  funext m
  simp only [← sum_scale]
  rw [exchange (fun o i => g m o * (x m i * a i o))]
  apply congrArg sum
  funext i
  rw [Rat.mul_comm (sum _), ← sum_scale]
  apply congrArg sum
  funext o
  grind

def col (x : Mat M I) (s : Vec I) : Mat M I := fun m i => x m i * s i
def reduceCol (g x : Mat M I) : Vec I := fun i => sum fun m => g m i * x m i

-- Coefficient of ε in (x + εt) ⊙ (s + εd) modulo ε².
def dcol (x : Mat M I) (s : Vec I) (t : Mat M I) (d : Vec I) : Mat M I :=
  fun m i => t m i * s i + x m i * d i

private theorem col_back (g x : Mat M I) (s : Vec I) (t : Mat M I) (d : Vec I) :
    pair g (dcol x s t d) = pair (col g s) t + dot (reduceCol g x) d := by
  unfold pair dot dcol col reduceCol
  simp only [Rat.mul_add, sum_add]
  rw [exchange (fun m i => g m i * (x m i * d i))]
  congr 1
  · apply congrArg sum
    funext m
    apply congrArg sum
    funext i
    grind
  · apply congrArg sum
    funext i
    rw [Rat.mul_comm (sum _), ← sum_scale]
    apply congrArg sum
    funext m
    grind

def inner (H : Mat I I) (A : Mat I O) (Ho : Mat O O) (u : Mat M I) :=
  mm (mm (mm u H) A) Ho

theorem stq_zero_transpose_vjp (H : Mat I I) (A : Mat I O) (Ho : Mat O O)
    (h : tr H = H) (ho : tr Ho = Ho) (x : Mat M I) (su : Vec I) (sv : Vec O)
    (g : Mat M O) (tx : Mat M I) (tu : Vec I) (tv : Vec O) :
    let z := inner H A Ho (col x su)
    let dz := inner H A Ho (dcol x su tx tu)
    let dy := dcol z sv dz tv
    let dtilde := mm (mm (col g sv) Ho) (tr A)
    let du := mm dtilde H
    pair g dy = pair (col du su) tx + dot (reduceCol du x) tu + dot (reduceCol g z) tv := by
  dsimp only [inner]
  rw [col_back, mm_back, ho, mm_back, mm_back, h, col_back]

end BentoTuneStq
