import BentoTuneSinkhornDp.Finite

namespace BentoTuneSinkhornDp

variable {n d : Nat}

def mix (p : Vec n) (k : Fin n → Vec d) : Vec d :=
  fun c => sum fun j => p j * k j c

theorem dot_mix (g : Vec d) (p : Vec n) (k : Fin n → Vec d) :
    dot g (mix p k) = dot p (fun j => dot g (k j)) := by
  induction n with
  | zero =>
    simp only [dot, mix, sum, Rat.mul_zero, sum_const]
  | succ n ih =>
    have h := ih (fun j => p j.succ) (fun j => k j.succ)
    unfold dot mix at *
    rw [sum, ← h, ← sum_scale, ← sum_add]
    apply sum_eq
    intro i
    rw [sum]
    grind

def sink (p : Vec n) := 1 - sum p

-- The sink contributes to normalization only. Q is fixed in this direction.
def outputTangent (p : Vec n) (k dk : Fin n → Vec d) (q : Vec d) (ds : Rat) : Vec d :=
  let dp := softTangent p (fun j => dot q (dk j)) (sink p * ds)
  fun c => mix dp k c + mix p dk c

def valueGrad (k : Fin n → Vec d) (g : Vec d) : Vec n := fun j => dot g (k j)

def sharedGrad (p : Vec n) (k : Fin n → Vec d) (q g : Vec d) (j : Fin n) : Vec d :=
  fun c => pull p (valueGrad k g) j * q c + p j * g c

theorem sparse_attn_kv_shared_sink_and_mask (p : Vec n) (k dk : Fin n → Vec d)
    (q g : Vec d) (ds : Rat) :
    dot g (outputTangent p k dk q ds) =
      (-sink p * dot (valueGrad k g) p) * ds +
      sum (fun j => dot (sharedGrad p k q g j) (dk j)) ∧
    ∀ j, p j = 0 → pull p (valueGrad k g) j = 0 ∧ ∀ c, sharedGrad p k q g j c = 0 := by
  constructor
  · let z := fun j => dot q (dk j)
    let dp := softTangent p z (sink p * ds)
    have left : dot g (outputTangent p k dk q ds) =
        dot g (mix dp k) + dot g (mix p dk) := by
      unfold dot
      rw [← sum_add]
      exact sum_eq fun _ => Rat.mul_add ..
    have right : sum (fun j => dot (sharedGrad p k q g j) (dk j)) =
        dot (pull p (valueGrad k g)) z + dot p (valueGrad dk g) := by
      unfold dot
      rw [← sum_add]
      apply sum_eq
      intro j
      unfold z valueGrad dot sharedGrad
      rw [← sum_scale, ← sum_scale (p j), ← sum_add]
      exact sum_eq fun i => by unfold valueGrad dot; grind
    rw [left, right, dot_mix, dot_mix, show dot dp (fun j => dot g (k j)) =
        dot (valueGrad k g) dp from sum_eq fun _ => Rat.mul_comm ..]
    unfold dp
    rw [soft_adjoint]
    unfold valueGrad
    grind
  · intro j h
    simp [sharedGrad, pull, h, Rat.zero_add]

end BentoTuneSinkhornDp
