import Std

namespace BentoTuneStq

variable {n : Nat}

def sum : {n : Nat} → (Fin n → Rat) → Rat
  | 0, _ => 0
  | _+1, f => f 0 + sum (fun i => f i.succ)

theorem sum_add (f g : Fin n → Rat) :
    sum (fun i => f i + g i) = sum f + sum g := by
  induction n with
  | zero => simp only [sum]; grind
  | succ n ih => simp only [sum]; rw [ih (fun i => f i.succ) (fun i => g i.succ)]; grind

theorem sum_scale (a : Rat) (f : Fin n → Rat) :
    sum (fun i => a * f i) = a * sum f := by
  induction n with
  | zero => simp only [sum]; grind
  | succ n ih => simp only [sum]; rw [ih, Rat.mul_add]

variable {m : Nat}

abbrev Vec (i : Nat) := Fin i → Rat
abbrev Mat (i j : Nat) := Fin i → Vec j

theorem exchange (f : Mat m n) :
    sum (fun i => sum (f i)) = sum (fun j => sum (fun i => f i j)) := by
  induction m with
  | zero =>
    simp only [sum]
    clear f
    induction n with
    | zero => rfl
    | succ n ih => rw [sum, Rat.zero_add, ← ih]
  | succ m ih =>
    simp only [sum]
    rw [ih (fun i => f i.succ), sum_add (f 0)]

def dot (x y : Vec n) := sum fun i => x i * y i
def pair (x y : Mat m n) := sum fun i => dot (x i) (y i)

end BentoTuneStq
