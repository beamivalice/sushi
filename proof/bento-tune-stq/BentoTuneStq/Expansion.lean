import BentoTuneStq.STQ
import BentoTuneStq.Fold

namespace BentoTuneStq
variable {M I O E C K : Nat}

def shift (x t : Vec I) (a : Rat) : Vec I := fun i => x i + a * t i
def move (x t : Mat M I) (a : Rat) : Mat M I := fun m => shift (x m) (t m) a

private theorem mm_move (x t : Mat M I) (a : Rat) (w : Mat I O) :
    mm (move x t a) w = move (mm x w) (mm t w) a := by
  funext m o
  simp only [mm, move, shift, Rat.add_mul, Rat.mul_assoc, sum_add, sum_scale]

private theorem inner_move (H : Mat I I) (A : Mat I O) (Ho : Mat O O)
    (x t : Mat M I) (a : Rat) :
    inner H A Ho (move x t a) = move (inner H A Ho x) (inner H A Ho t) a := by
  simp only [inner, mm_move]

def forward (H : Mat I I) (A : Mat I O) (Ho : Mat O O)
    (x : Mat M I) (su : Vec I) (sv : Vec O) :=
  col (inner H A Ho (col x su)) sv

theorem stq_expansion (H : Mat I I) (A : Mat I O) (Ho : Mat O O)
    (x tx : Mat M I) (su tu : Vec I) (sv tv : Vec O) (a : Rat) :
    let z := inner H A Ho (col x su)
    let dz := inner H A Ho (dcol x su tx tu)
    let q := inner H A Ho (col tx tu)
    forward H A Ho (move x tx a) (shift su tu a) (shift sv tv a) =
      move (forward H A Ho x su sv)
        (move (dcol z sv dz tv) (move (dcol dz sv q tv) (col q tv) a) a) a := by
  have h : col (move x tx a) (shift su tu a) =
      move (col x su) (move (dcol x su tx tu) (col tx tu) a) a := by
    funext m i
    unfold move shift col dcol
    grind
  unfold forward
  rw [h, inner_move, inner_move]
  funext m o
  simp only [move, shift, col, dcol]
  grind

theorem fold_expansion (base delta td : Mat E C) (k : Vec E)
    (grp : Fin E → Fin K) (g tg : Vec K) (a : Rat) :
    let u := unfolded base delta k
    let tangent := foldTangent base u td k grp g tg
    foldScale (unfolded base (move delta td a) k) grp (shift g tg a) =
      move (foldScale u grp g)
        (move tangent (fun e c => base e c * (k e * td e c) * tg (grp e)) a) a := by
  funext e c
  simp only [move, shift, unfolded, foldScale, foldTangent]
  grind

end BentoTuneStq
