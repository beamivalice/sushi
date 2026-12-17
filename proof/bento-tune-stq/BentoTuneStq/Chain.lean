import BentoTuneStq.Finite

namespace BentoTuneStq
variable {N P D : Nat}

structure State (N P : Nat) where
  g : Vec N
  gp : Vec N
  pending : Vec P

def scaleVec (s : Rat) (v : Vec N) : Vec N := fun i => s * v i

def scaleState (s : Rat) (x : State N P) : State N P :=
  ⟨scaleVec s x.g, scaleVec s x.gp, scaleVec s x.pending⟩

-- Both maps see the entire state. Only homogeneity of the linear VJP is needed.
structure Layer (N P D : Nat) where
  r : Rat
  positive : 0 < r
  back : State N P → State N P
  grad : State N P → Vec D
  back_scale : ∀ s x, back (scaleState s x) = scaleState s (back x)
  grad_scale : ∀ s x, grad (scaleState s x) = scaleVec s (grad x)

def plain : List (Layer N P D) → State N P → List (Vec D)
  | [], _ => []
  | l :: ls, x => l.grad x :: plain ls (l.back x)

def rescaled : List (Layer N P D) → Rat → State N P → List (Vec D)
  | [], _, _ => []
  | l :: ls, s, x =>
    let y := scaleState l.r x
    let next := s * l.r
    (fun i => l.grad y i / next) :: rescaled ls next (l.back y)

private theorem combine (a b : Rat) (x : State N P) :
    scaleState b (scaleState a x) = scaleState (a*b) x := by
  have eq {n : Nat} (v : Vec n) : scaleVec b (scaleVec a v) = scaleVec (a*b) v := by
    funext i
    unfold scaleVec
    grind
  simp only [scaleState, eq]

theorem cotangent_rescale_exact_invariance (ls : List (Layer N P D))
    (seed : Rat) (hs : 0 < seed) (x : State N P) :
    rescaled ls seed (scaleState seed x) = plain ls x := by
  induction ls generalizing seed x with
  | nil => rfl
  | cons l ls ih =>
    have hp := Rat.mul_pos hs l.positive
    simp only [rescaled, plain, combine, l.back_scale, l.grad_scale, ih _ hp]
    congr 1
    funext i
    unfold scaleVec
    rw [Rat.mul_comm, Rat.div_def, Rat.mul_assoc, Rat.mul_inv_cancel _ (by grind), Rat.mul_one]

end BentoTuneStq
