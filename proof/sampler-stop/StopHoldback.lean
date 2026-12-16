/-
  Streaming client stops, ref-sushi 59d2d65db.
  src/stop_sequences.zig:27-35,40-118,146-157,203-220,240-250,261-291.
  Scan by increasing start, then increasing length (the earliest comparator).
  A complete EF B7 91 is one invisible unit (src/reply_tags.zig:210,482-483).
  All other units are individual bytes. No decoding of the stop strings.
-/
import Std
namespace StopHoldback
abbrev Bytes := List UInt8
abbrev Text := List (Option UInt8)
abbrev Stops := List Bytes
def visible (x : Text) : Bytes := x.filterMap id
def raw (x : Text) : Bytes := x.flatMap fun b => match b with
  | none => [0xef,0xb7,0x91]
  | some c => [c]

@[simp] private theorem visible_append (x y : Text) : visible (x ++ y) = visible x ++ visible y :=
  List.filterMap_append
@[simp] private theorem visible_plain (x : Bytes) : visible (x.map some) = x := by
  induction x <;> simp_all [visible]

-- Enumerating nonempty prefixes shortest first also ignores empty request entries.
def fronts : Bytes → List Bytes
  | [] => []
  | b::bs => [b] :: (fronts bs).map (b :: ·)

theorem fronts_mem (s x : Bytes) : s ∈ fronts x ↔ s ≠ [] ∧ s <+: x := by
  induction x generalizing s with
  | nil => simp [fronts]
  | cons b xs ih =>
    cases s with
    | nil => simp [fronts]
    | cons c cs =>
      simp [fronts, ih, List.cons_prefix_cons]
      cases cs <;> simp <;> grind

theorem fronts_grow (x y : Bytes) : fronts x <+: fronts (x ++ y) := by
  induction x with
  | nil => simp [fronts]
  | cons b bs ih => exact (List.prefix_cons_inj _).mpr (ih.map _)

def hit (ss : Stops) (x : Bytes) := (fronts x).find? (fun s => ss.contains s)
def pending (ss : Stops) (x : Bytes) :=
  ss.any fun s => decide (x.length < s.length) && x.isPrefixOf s

theorem miss (ss : Stops) (x : Bytes) :
    hit ss x = none ↔ ∀ s ∈ ss, s ≠ [] → ¬ s <+: x := by
  simp only [hit, List.find?_eq_none, fronts_mem, List.contains_iff_mem]
  grind

theorem hit_stable {ss : Stops} {x s : Bytes} (h : hit ss x = some s) (y : Bytes) :
    hit ss (x ++ y) = some s := (fronts_grow x y).find?_eq_some h

theorem pending_iff (ss : Stops) (x : Bytes) :
    pending ss x = true ↔ ∃ s ∈ ss, x.length < s.length ∧ x <+: s := by
  simp [pending, List.isPrefixOf_iff_prefix]

theorem miss_stable {ss : Stops} {x : Bytes} (h : hit ss x = none)
    (p : pending ss x = false) (y : Bytes) : hit ss (x ++ y) = none := by
  apply (miss ..).mpr
  intro s hs ne pre
  have no := (miss ..).mp h s hs ne
  rcases List.prefix_or_prefix_of_prefix pre (List.prefix_append x y) with a | a
  · exact no a
  have lt : x.length < s.length := by
    have := a.length_le
    apply Classical.byContradiction
    intro e
    exact no (by rw [a.eq_of_length (by omega)]; simp)
  have := (pending_iff ..).mpr ⟨s, hs, lt, a⟩
  simp [p] at this

structure Result where
  out : Text := []
  held : Text := []
  stop : Option Bytes := none
  deriving DecidableEq

def emit (x : Text) (r : Result) : Result := { r with out := x ++ r.out }

-- A hit wins equality with wait_from. Advancing over a missed lead is
-- harmless since dropping it preserves both tests at that position.
def scan (ss : Stops) (final : Bool) : Text → Result
  | [] => {}
  | b::xs =>
    match hit ss (visible (b::xs)) with
    | some s => { stop := some s }
    | none => if !final && pending ss (visible (b::xs)) then { held := b::xs }
              else emit [b] (scan ss final xs)

def resume (ss : Stops) (r : Result) (y : Text) : Result :=
  match r.stop with
  | some _ => r
  | none => emit r.out (scan ss true (r.held ++ y))

theorem resume_emit (ss : Stops) (r : Result) (x y : Text) :
    resume ss (emit x r) y = emit x (resume ss r y) := by
  cases r with | mk o h s => cases s <;> simp [emit, resume]

theorem release_correct (ss : Stops) (x y : Text) :
    resume ss (scan ss false x) y = scan ss true (x ++ y) := by
  induction x with
  | nil => simp [scan, resume, emit]
  | cons b xs ih =>
    rw [scan]
    cases h : hit ss (visible (b::xs)) with
    | some s =>
      have e := hit_stable h (visible y)
      rw [← visible_append] at e
      simp only [List.cons_append] at e ⊢
      rw [scan, e]
      rfl
    | none =>
      cases p : pending ss (visible (b::xs)) with
      | true => simp [resume, emit]
      | false =>
        have e := miss_stable h p (visible y)
        rw [← visible_append] at e
        simp only [List.cons_append] at e ⊢
        simp only [Bool.and_false, Bool.false_eq_true, ↓reduceIte, resume_emit, ih]
        conv => rhs; rw [scan, e]
        rfl

theorem output_prefix (ss : Stops) (f : Bool) (x : Text) :
    (scan ss f x).out <+: x := by
  induction x with
  | nil => simp [scan]
  | cons b xs ih =>
    rw [scan]
    split
    · simp
    split
    · simp
    exact (List.prefix_cons_inj b).mpr ih

theorem no_leak (ss : Stops) (f : Bool) (x : Text) {s : Bytes}
    (hs : s ∈ ss) (ne : s ≠ []) : ¬ s <:+: visible (scan ss f x).out := by
  induction x with
  | nil => simp [scan, visible, ne]
  | cons b xs ih =>
    rw [scan]
    split
    · simp [visible, ne]
    next h =>
      split
      · simp [visible, ne]
      cases b with
      | none => exact ih
      | some c =>
        rw [show visible (emit [some c] (scan ss f xs)).out =
              c :: visible (scan ss f xs).out from rfl, List.infix_cons_iff]
        exact fun leak => (miss ..).mp h s hs ne
          ((leak.resolve_right ih).trans ((List.prefix_cons_inj (some c) |>.mpr
            (output_prefix ss f xs)).filterMap id))

def longest (ss : Stops) : Nat := (ss.map List.length).foldr max 0

theorem length_bound {s : Bytes} {ss : Stops} (h : s ∈ ss) : s.length ≤ longest ss := by
  induction ss with
  | nil => contradiction
  | cons a l ih =>
    change s.length ≤ max a.length (longest l)
    rcases List.mem_cons.mp h with rfl | h
    · omega
    · have := ih h
      omega

theorem held_bound (ss : Stops) (x : Text) :
    (visible (scan ss false x).held).length ≤ longest ss - 1 := by
  induction x with
  | nil => simp [scan, visible]
  | cons b xs ih =>
    rw [scan]
    split
    · simp [visible]
    split
    next h =>
      simp only [Bool.not_false, Bool.true_and] at h
      obtain ⟨s,hs,lt,_⟩ := (pending_iff ..).mp h
      have := length_bound hs
      dsimp
      omega
    exact ih

-- src/stop_sequences.zig:162-176. After three continuation bytes
-- the inspected byte is itself a continuation, hence the zero result.
def width (b : UInt8) : Nat :=
  if b &&& 0x80 == 0 then 1 else if b &&& 0xe0 == 0xc0 then 2 else
  if b &&& 0xf0 == 0xe0 then 3 else if b &&& 0xf8 == 0xf0 then 4 else 0
def cont (b : UInt8) : Bool := b &&& 0xc0 == 0x80
def need (b : UInt8) (n : Nat) := if n < width b then n else 0
def trailing (x : Bytes) : Nat :=
  match x.reverse with
  | [] => 0
  | a::xs => if !cont a then need a 1 else
    match xs with
    | [] => 0
    | b::ys => if !cont b then need b 2 else
      match ys with
      | [] => 0
      | c::_ => need c 3

theorem carry_bound (x : Bytes) : trailing x ≤ 3 := by
  unfold trailing need
  split <;> repeat' first | omega | split

theorem incomplete_one (x : Bytes) (a : UInt8) (h : cont a = false) (w : 1 < width a) :
    trailing (x ++ [a]) = 1 := by simp [trailing, h, need, w]
theorem incomplete_two (x : Bytes) (a b : UInt8) (h : cont a = false)
    (k : cont b = true) (w : 2 < width a) :
    trailing (x ++ [a,b]) = 2 := by simp [trailing, h, k, need, w]
theorem incomplete_three (x : Bytes) (a b c : UInt8)
    (k : cont b = true) (l : cont c = true) (w : 3 < width a) :
    trailing (x ++ [a,b,c]) = 3 := by simp [trailing, k, l, need, w]

theorem overlap_waits : (scan [[65,66,67,68],[66,67]] false [some 65,some 66,some 67]).held =
    [some 65,some 66,some 67] := by decide
theorem overlap_eof : scan [[65,66,67,68],[66,67]] true [some 65,some 66,some 67] =
    { out := [some 65], stop := some [66,67] } := by decide
theorem shortest_tie : scan [[65,66],[65]] false [some 65,some 66] =
    { stop := some [65] } := by decide
-- A complete last scalar with its indicated number of continuation
-- bytes leaves no carry. This is a byte-shape test, not Unicode validation.
theorem complete_scalar (x : Bytes) (a : UInt8) (cs : Bytes)
    (ha : cont a = false) (hc : ∀ c ∈ cs, cont c = true)
    (hw : width a = cs.length + 1) : trailing (x ++ a::cs) = 0 := by
  have h : width a ≤ 4 := by unfold width; repeat' first | omega | split
  match cs with
  | [] => simp [trailing,need,ha,hw]
  | [b] => simp [trailing,need,ha,hw,hc b (by simp)]
  | [b,c] => simp [trailing,need,hw,hc b (by simp),hc c (by simp)]
  | [b,c,d] =>
    have hb := hc b (by simp)
    have wb : width b = 0 :=
      (show ∀ u : UInt8, cont u = true → width u = 0 by decide +kernel) b hb
    simp [trailing,need,wb,hc c (by simp),hc d (by simp)]
  | _::_::_::_::_ => simp at hw; omega

-- Raw Gate including tag recognition, even when chunks split a marker.
def marker : Bytes := [0xef,0xb7,0x91]
def parse : Bytes → Text
  | [] => []
  | a::xs => if marker <+: a::xs then none :: parse (xs.drop 2)
             else some a :: parse xs
termination_by x => x.length
decreasing_by all_goals simp <;> omega

theorem raw_parse (x : Bytes) : raw (parse x) = x := by
  induction x using parse.induct with
  | case1 => rw [parse]; rfl
  | case2 a xs h ih =>
    rw [parse,ite_eq_left h]
    change marker ++ raw (parse (xs.drop 2)) = _
    rw [ih]
    have eq := List.prefix_iff_eq_take.mp h
    exact (congrArg (· ++ xs.drop 2) eq).trans (List.take_append_drop 3 (a::xs))
  | case3 a xs h ih =>
    rw [parse,ite_eq_right h]
    exact congrArg (a :: ·) ih

def Boundary (x y : Bytes) : Prop :=
  ∀ u, u <:+ x → u ≠ [] → marker <+: u ++ y → marker <+: u

theorem parse_join (x y : Bytes) (h : Boundary x y) :
    parse (x ++ y) = parse x ++ parse y := by
  induction x using parse.induct with
  | case1 => simp [parse]
  | case2 a xs hm ih =>
    have len := hm.length_le
    change 3 ≤ xs.length + 1 at len
    have g : Boundary (xs.drop 2) y :=
      fun u hu => h u (hu.trans ((List.drop_suffix 2 xs).trans (List.suffix_cons a xs)))
    rw [List.cons_append,parse,ite_eq_left (show marker <+: a :: (xs ++ y) from hm.trans (List.prefix_append _ y)),
        List.drop_append_of_le_length (by omega),ih g,parse,ite_eq_left hm]
    rfl
  | case3 a xs hm ih =>
    have g : Boundary xs y := fun u hu => h u (hu.trans (List.suffix_cons a xs))
    have e : ¬ marker <+: (a::xs) ++ y := fun p => hm (h _ (by simp) (by simp) p)
    rw [List.cons_append,parse,ite_eq_right (show ¬ marker <+: a :: (xs ++ y) from e),ih g,parse,ite_eq_right hm]
    rfl

theorem carry_start (x : Bytes) (n : Nat) (hn : n = x.length - trailing x) :
    x.drop n = [] ∨ ∃ b bs, x.drop n = b::bs ∧ cont b = false := by
  subst n
  generalize hx : x.reverse = v
  have e : x = v.reverse := by simp [← hx]
  unfold trailing
  rw [hx]
  cases v with
  | nil => simp [e]
  | cons a xs =>
    cases xs with
    | nil => simp [e,need]; repeat' first | split | simp_all
    | cons b ys =>
      cases ys with
      | nil => simp [e,need]; repeat' first | split | simp_all
      | cons c zs =>
        have hc : 3 < width c → cont c = false := by
          exact (show ∀ d : UInt8, 3 < width d → cont d = false by decide +kernel) c
        simp only [need]
        repeat' split
        all_goals simp_all [List.append_assoc]
        all_goals try rw [← List.length_reverse (as := zs), List.drop_length_add_append]; simp_all
        all_goals try rw [← List.length_reverse (as := zs), List.drop_left]; simp_all

theorem utf_boundary (x y : Bytes) (n : Nat) (hn : n = x.length - trailing x) :
    Boundary (x.take n) (x.drop n ++ y) := by
  intro u hu ne h
  rcases List.prefix_or_prefix_of_prefix h (List.prefix_append u _) with p | p
  · exact p
  have short : u = [0xef] ∨ u = [0xef,0xb7] ∨ u = marker := by
    have le := p.length_le
    change u.length ≤ 3 at le
    rw [List.prefix_iff_eq_take] at p
    have nz : u.length ≠ 0 := by simpa
    have : u.length = 1 ∨ u.length = 2 ∨ u.length = 3 := by omega
    rcases this with g|g|g <;> rw [g] at p
    · exact .inl p
    · exact .inr (.inl p)
    · exact .inr (.inr p)
  rcases carry_start x n hn with nil | ⟨b,bs,e,hb⟩
  · have t : x.take n = x := by simpa [nil] using List.take_append_drop n x
    rw [t] at hu
    have z : trailing x = 0 := by
      have := congrArg List.length t
      rw [List.length_take] at this
      have := List.drop_eq_nil_iff.mp nil
      by_cases ex : x = []
      · subst x; rfl
      have : x.length ≠ 0 := by simpa
      omega
    obtain ⟨w,rfl⟩ := hu
    rcases short with rfl | rfl | rfl
    · rw [incomplete_one w 0xef (by decide) (by decide)] at z; contradiction
    · rw [incomplete_two w 0xef 0xb7 (by decide) (by decide) (by decide)] at z; contradiction
    · simp
  · rw [e] at h
    rcases short with rfl | rfl | rfl
    · simp [marker,List.cons_prefix_cons] at h
      obtain ⟨eq,_⟩ := h; subst b; contradiction
    · simp [marker,List.cons_prefix_cons] at h
      subst b; contradiction
    · simp

theorem held_suffix (ss : Stops) (x : Text) : (scan ss false x).held <:+ x := by
  induction x with
  | nil => simp [scan]
  | cons b xs ih =>
    rw [scan]
    split
    · simp
    split
    · simp
    exact ih.trans (List.suffix_cons _ _)

theorem parse_suffix (x t : Text) (y : Bytes)
    (e : parse (raw x ++ y) = x ++ parse y) (h : t <:+ x) :
    parse (raw t ++ y) = t ++ parse y := by
  obtain ⟨w,rfl⟩ := h
  induction w with
  | nil => exact e
  | cons a w ih =>
    apply ih
    cases a with
    | none =>
      change parse (0xef :: 0xb7 :: 0x91 :: (raw (w ++ t) ++ y)) = none :: _ at e
      rw [parse,ite_eq_left (by exact ⟨_,rfl⟩)] at e
      exact (List.cons.inj e).2
    | some b =>
      change parse (b :: (raw (w ++ t) ++ y)) = some b :: _ at e
      rw [parse] at e
      split at e
      · simp at e
      · exact (List.cons.inj e).2

def gate (ss : Stops) (buf : Bytes) : List Bytes → Result
  | [] => scan ss true (parse buf)
  | x::xs =>
    let t := buf ++ x
    let n := t.length - trailing t
    let r := scan ss false (parse (t.take n))
    match r.stop with
    | some _ => r
    | none => emit r.out (gate ss (raw r.held ++ t.drop n) xs)

theorem gate_whole (ss : Stops) (buf : Bytes) (xs : List Bytes) :
    gate ss buf xs = scan ss true (parse (buf ++ xs.flatten)) := by
  induction xs generalizing buf with
  | nil => simp [gate]
  | cons x xs ih =>
    let t := buf ++ x
    let n := t.length - trailing t
    let a := t.take n
    let b := t.drop n ++ xs.flatten
    have join : parse (a ++ b) = parse a ++ parse b :=
      parse_join _ _ (utf_boundary t xs.flatten n rfl)
    have step := release_correct ss (parse a) (parse b)
    have tail := parse_suffix _ _ b (by rw [raw_parse]; exact join) (held_suffix ss (parse a))
    rw [← join, show a ++ b = t ++ xs.flatten by
      unfold a b; rw [← List.append_assoc,List.take_append_drop]] at step
    rw [gate,List.flatten_cons,← List.append_assoc,← step]
    unfold resume
    dsimp only [a,b,n,t] at tail ⊢
    split
    · rfl
    · rw [ih,List.append_assoc,tail]

theorem gate_bytewise (ss : Stops) (xs : List Bytes) :
    gate ss [] xs = gate ss [] (xs.flatten.map fun b => [b]) := by
  rw [gate_whole,gate_whole]
  suffices (xs.flatten.map fun b => [b]).flatten = xs.flatten by rw [this]
  generalize xs.flatten = l
  induction l <;> simp_all

theorem gate_safe (ss : Stops) (xs : List Bytes) {s : Bytes} (hs : s ∈ ss) (ne : s ≠ []) :
    ¬ s <:+: visible (gate ss [] xs).out := by
  rw [gate_whole]
  exact no_leak _ _ _ hs ne

theorem raw_plain (x : Text) (h : none ∉ x) : raw x = visible x := by
  induction x with
  | nil => rfl
  | cons a l ih =>
    cases a with
    | none => simp at h
    | some b =>
      simp only [List.mem_cons,reduceCtorEq,false_or] at h
      exact congrArg (b :: ·) (ih h)

theorem gate_raw_safe (ss : Stops) (xs : List Bytes) {s : Bytes} (hs : s ∈ ss) (ne : s ≠ [])
    (plain : none ∉ parse xs.flatten) : ¬ s <:+: raw (gate ss [] xs).out := by
  have clean : none ∉ (gate ss [] xs).out := by
    rw [gate_whole,List.nil_append]
    exact fun h => plain ((output_prefix ..).mem h)
  rw [raw_plain _ clean]
  exact gate_safe ss xs hs ne

theorem plain_bound (ss : Stops) (x : Text) (plain : none ∉ x) :
    (raw (scan ss false x).held).length ≤ longest ss - 1 := by
  rw [raw_plain _ (fun h => plain ((held_suffix ss x).mem h))]
  exact held_bound ss x

theorem total_bound (ss : Stops) (x : Bytes) (n : Nat) (hn : n = x.length - trailing x)
    (plain : none ∉ parse (x.take n)) :
    (raw (scan ss false (parse (x.take n))).held ++ x.drop n).length ≤ longest ss - 1 + 3 := by
  rw [List.length_append,List.length_drop]
  have := plain_bound ss _ plain
  have := carry_bound x
  omega

theorem lead_unbounded (n : Nat) :
    (raw (scan [[88]] false (List.replicate n none)).held).length = 3*n := by
  have e : ∀ m, visible (List.replicate m none) = [] := by
    intro m
    induction m with
    | zero => rfl
    | succ m ih => exact ih
  have h : (scan [[88]] false (List.replicate n none)).held = List.replicate n none := by
    cases n with
    | zero => rfl
    | succ n =>
      rw [List.replicate_succ,scan,show visible (none :: List.replicate n none) = [] from e n]
      rfl
  rw [h]
  clear h
  induction n with
  | zero => rfl
  | succ n ih =>
    change (raw (List.replicate n none)).length + 1 + 1 + 1 = _
    omega

theorem carry_only : trailing [0xf0,0x9f,0x8e] = 3 := by decide
theorem finish_incomplete : raw (gate [] [] [[0xe2]]).out = [0xe2] := by
  rw [gate_whole]; decide +kernel
theorem stop_silence : gate [[88]] [] [[88,0xe2],[0x82,0xac]] =
    { stop := some [88] } := by decide +kernel
theorem raw_counterexample : raw (gate [marker] [] [[0xef],[0xb7],[0x91]]).out = marker := by
  rw [gate_whole]; decide +kernel
theorem malformed_stop : raw (gate [[0x82]] [] [[0xe2,0x82,0xac]]).out = [0xe2] := by
  rw [gate_whole]; decide +kernel
end StopHoldback
