import Std
/- Sushi 59d2d65db. Token, checkpoint and candidate semantics.
   Lengths are widened naturals. Word fields are unsigned. -/
namespace PrefixSoundness
abbrev Tokens := List (BitVec 32)

/-- Scalar first mismatch semantics of prefix_policy.zig:479-495. -/
def common : Tokens → Tokens → Nat
  | a::as, b::bs => if a = b then common as bs + 1 else 0
  | _, _ => 0

theorem common_spec (xs ys : Tokens) (n : Nat) :
    n ≤ common xs ys ↔ n ≤ xs.length ∧ n ≤ ys.length ∧ xs.take n = ys.take n := by
  induction xs generalizing n ys with
  | nil => simp [common]; grind
  | cons a as ih =>
    cases ys with
    | nil => simp [common]; grind
    | cons b bs =>
      cases n with
      | zero => simp
      | succ n =>
        by_cases h : a = b <;> simp [common, h, ih] <;> grind

-- prefix_cache_types.zig:267-279, prefix_cache_index.zig:340-352.
private theorem split_head (xs ys : Tokens) (h : Nat) (ok : h ≤ common xs ys) :
    common xs ys = h + common (xs.drop h) (ys.drop h) := by
  induction h generalizing xs ys with
  | zero => simp
  | succ n ih =>
    cases xs <;> cases ys <;> simp [common] at ok
    split at ok <;> simp_all [common] <;> grind

theorem bounded_head (xs ys : Tokens) (cap : Nat)
    (h : min 8 cap ≤ common xs ys) :
    min cap (common xs ys) = min 8 cap +
      min (cap - min 8 cap) (common (xs.drop (min 8 cap)) (ys.drop (min 8 cap))) := by
  rw [split_head xs ys _ h]
  omega

-- prefix_policy.zig:973-993. Pairs are (span.key,next.start) from adjacent spans.
abbrev Key := BitVec 64
def media (ek rk : Key) (es rs : Option Nat) (pairs : List (Key × Nat)) : Option Nat :=
  let agree := es = none ∨ rs = none ∨ es = rs
  if (ek = 0 ∧ rk = 0) ∨ (ek = rk ∧ agree) then some (2^64-1)
  else
    let next := if ek ≠ 0 ∧ agree then
      (pairs.find? (fun p => p.1 == ek)).map Prod.snd else none
    match next with
    | some k => some k
    | none =>
      if (ek ≠ 0 ∧ es = none) ∨ (rk ≠ 0 ∧ rs = none) then none
      else match es, rs with
        | some a, some b => some (min a b)
        | some a, _ => some a
        | _, r => r

theorem foreign_media (a b : Key) (ha : a ≠ 0) (hab : a ≠ b) (i j : Nat) :
    media a b (some i) (some j) [] = some (min i j) := by
  simp [media, hab]; grind

theorem chained_media : media 7 9 (some 5) (some 5) [(7,32)] = some 32 := by decide
theorem unknown_boundary : media 7 9 none (some 5) [] = none := by decide

-- kv_quant_config.zig:15-39. RAM checkout and disk poison/rings are separate exclusions.
structure Quant where
  affine : Bool
  bits : BitVec 8
  groupSize : BitVec 32
  deriving DecidableEq

structure Entry where
  tokens : Tokens
  quant : Quant
  kv : BitVec 32
  poisoned : Bool
  ringed : Bool
  checkedOut : Bool
  points : List Nat

-- kv_disk_restore.zig:165-188,208-230. None and unusable both score zero.
def usable (e : Entry) (p : Tokens) (q : Quant) (cap : Option Nat) (hybrid : Bool) :=
  if e.poisoned ∨ (hybrid = false ∧ e.ringed = true) ∨ e.quant ≠ q then 0
  else min (min (common e.tokens p) e.kv.toNat) (cap.getD 0)

theorem disk_bounds {e : Entry} {p q c h} (hit : 0 < usable e p q c h) :
    e.quant = q ∧ e.poisoned = false ∧ usable e p q c h ≤ e.kv.toNat ∧
    usable e p q c h ≤ c.getD 0 ∧ usable e p q c h ≤ common e.tokens p := by
  unfold usable at *
  split at * <;> grind

def ram (e : Entry) (p : Tokens) (q : Quant) (cap : Option Nat) :=
  if e.checkedOut ∨ e.quant ≠ q then 0 else min (common e.tokens p) (cap.getD 0)

theorem ram_bounds {e : Entry} {p q c} (hit : 0 < ram e p q c) :
    e.quant = q ∧ e.checkedOut = false ∧ ram e p q c ≤ common e.tokens p ∧
    ram e p q c ≤ c.getD 0 := by
  unfold ram at *
  split at * <;> grind

-- prefix_cache_index.zig:245-247,671-676,857-890.
def clamp (n p : Nat) := if n = p ∧ n > 1 then n-1 else n

private theorem clamp_le (n p : Nat) : clamp n p ≤ n := by unfold clamp; split <;> omega

theorem restored_prefix {xs p : Tokens} {n : Nat} (h : n ≤ common xs p) :
    let l := clamp n p.length
    0 ≤ l ∧ l ≤ p.length ∧ l ≤ xs.length ∧ xs.take l = p.take l := by
  have t := (common_spec xs p _).mp (Nat.le_trans (clamp_le n p.length) h)
  exact ⟨Nat.zero_le _, t.2.1, t.1, t.2.2⟩

-- kv_disk_index.zig:367-374. Zero is also the no-positive-hit sentinel.
def highest (limit : Nat) : List Nat → Nat
  | [] => 0
  | x::xs => if x > limit then 0 else
      match xs with
      | [] => x
      | y::ys => if y > limit then x else highest limit (y::ys)

private theorem highest_valid (k : Nat) (xs : List Nat) :
    highest k xs ≤ k ∧ (highest k xs = 0 ∨ highest k xs ∈ xs) := by
  induction xs with
  | nil => simp [highest]
  | cons x xs ih =>
    rw [highest.eq_def]
    cases xs <;> simp only [List.mem_cons] at * <;> grind

theorem highest_max (k x : Nat) (xs : List Nat) (sorted : xs.Pairwise (· ≤ ·))
    (mem : x ∈ xs) (le : x ≤ k) : x ≤ highest k xs := by
  induction xs generalizing x with
  | nil => simp at mem
  | cons y ys ih =>
    rw [highest.eq_def]
    obtain ⟨lower, tail⟩ := List.pairwise_cons.mp sorted
    have yx : y ≤ x := by grind
    simp only [ite_eq_right (by omega : ¬y > k)]
    cases ys with
    | nil => simp_all
    | cons z zs =>
      simp only
      split
      · have := List.pairwise_cons.mp tail
        grind
      · rcases List.mem_cons.mp mem with rfl | m
        · exact Nat.le_trans (lower z (by simp)) (ih z tail (by simp) (by omega))
        · exact ih x tail m le

def hybridLen (e : Entry) (p : Tokens) (q : Quant) (cap : Option Nat) (limit : BitVec 32) :=
  highest (min (min (usable e p q cap true) limit.toNat) (p.length - 1)) e.points

theorem hybrid_alignment {e : Entry} {p q c k} (hit : 0 < hybridLen e p q c k) :
    hybridLen e p q c k ∈ e.points ∧ hybridLen e p q c k < p.length ∧
    hybridLen e p q c k ≤ common e.tokens p ∧ e.quant = q := by
  unfold hybridLen at *
  have v := highest_valid (min (min (usable e p q c true) k.toNat) (p.length - 1)) e.points
  have b := disk_bounds (e := e) (p := p) (q := q) (c := c) (h := true) (by omega)
  exact ⟨by grind, by omega, by omega, b.1⟩

-- prefix_cache_index.zig:138-172,365-371,734-746,789-826.
-- xs contains the positions passing layer/release/QSA checks, unique and sorted.
def ramCp (xs : List Nat) (shared prompt : Nat) :=
  highest (if shared = prompt ∧ shared > 1 ∧ highest shared xs = shared
           then shared - 1 else shared) xs

theorem ramCp_valid (xs : List Nat) (s p : Nat) (hs : s ≤ p) (hp : p > 1)
    (hit : 0 < ramCp xs s p) : ramCp xs s p ∈ xs ∧ ramCp xs s p ≤ s ∧ ramCp xs s p < p := by
  unfold ramCp at *
  have a := highest_valid s xs
  have b := highest_valid (s-1) xs
  split at * <;> grind

-- Lexicographic offer (prefix_policy.zig:803-810). Disk plain uses (usable,0),
-- hybrid (cp,0), ring (at,0). Equal scores keep the incumbent.
structure Score where
  effective : Nat
  shared : Nat
  idx : Nat
  deriving DecidableEq
def dominates (a b : Score) := a.effective > b.effective ∨
  (a.effective = b.effective ∧ a.shared ≥ b.shared)
def offer (a b : Score) :=
  if b.effective > a.effective ∨ (b.effective = a.effective ∧ b.shared > a.shared)
  then b else a
def best (xs : List Score) := xs.foldl offer (⟨0,0,0⟩ : Score)

theorem winner_source (xs : List Score) (a : Score) :
    xs.foldl offer a = a ∨ xs.foldl offer a ∈ xs := by
  induction xs generalizing a with
  | nil => simp
  | cons x xs ih =>
    simp only [List.foldl_cons, List.mem_cons]
    specialize ih (offer a x)
    unfold offer at *
    split at * <;> grind

private theorem fold_dominates (xs : List Score) (c : Score) : dominates (xs.foldl offer c) c := by
  induction xs generalizing c with
  | nil => simp [dominates]
  | cons y ys ih =>
    rw [List.foldl_cons]
    specialize ih (offer c y)
    unfold dominates offer at *
    grind

theorem winner_max (xs : List Score) (a b : Score) (h : b = a ∨ b ∈ xs) :
    dominates (xs.foldl offer a) b := by
  induction xs generalizing a with
  | nil => simp [dominates] at *; grind
  | cons x xs ih =>
    rw [List.foldl_cons]
    by_cases mem : b ∈ xs
    · exact ih _ (.inr mem)
    have aux := fold_dominates xs (offer a x)
    simp only [List.mem_cons] at h
    unfold dominates offer at *
    grind

theorem stable_tie (a b : Score) (e : a.effective = b.effective) (s : a.shared = b.shared) :
    offer a b = a := by simp [offer,e,s]

theorem hybrid_ranking_loss :
    (best [⟨highest 1024 [1024],1024,1⟩, ⟨highest 900 [768],900,2⟩]).idx = 1 ∧
    ramCp [1024] 1024 1024 = 0 ∧ ramCp [768] 900 1024 = 768 := by decide

-- kv_disk_restore.zig:251-259,2110. Coverage, not divisibility.
def ringOK (rows pos usableLen prompt window : Nat) :=
  let n := clamp (min usableLen pos) prompt
  rows ≠ 0 ∧ rows ≤ pos ∧ n ≥ pos - rows ∧ n - (pos - rows) ≥ min n window

theorem ring_coverage {r p u n w : Nat} (h : ringOK r p u n w) :
    p - r + min (clamp (min u p) n) w ≤ clamp (min u p) n := by
  unfold ringOK at h
  dsimp at h
  omega

def chunks (n : Nat) := (n + 1024 - 1) / 1024
theorem chunk_cover (n : Nat) (hn : n > 0) :
    (chunks n - 1)*1024 < n ∧ n ≤ chunks n * 1024 := by unfold chunks; omega
theorem partial_chunk : clamp 1024 1024 = 1023 ∧ chunks 1023 = 1 ∧ 1023 % 1024 ≠ 0 := by decide


-- Hash primitives parameterized by seed and message. Apple host byte order.
abbrev Bytes := List UInt8
abbrev Hash := Key → Bytes → Key
def leBytes {w : Nat} (x : BitVec w) : Bytes :=
  (List.range (w/8)).map fun i => UInt8.ofNat (x.toNat >>> (8*i))
def ascii (s : String) : Bytes := s.toUTF8.data.toList
def hex {w : Nat} (x : BitVec w) : Bytes :=
  (List.range (w/4)).reverse.map fun i =>
    let d := (x.toNat >>> (4*i)) % 16
    UInt8.ofNat (if d < 10 then 48+d else 87+d)

-- disk_format.zig:139-147. Cached token hashes feed recordsStamp
-- (prefix_cache_index.zig:1012-1050), never the common-prefix test.
def tokenHash (wy : Hash) (xs : Tokens) : Key := wy 0 (xs.flatMap leBytes) ||| 1
theorem tokenHash_nonzero (wy : Hash) (xs : Tokens) : tokenHash wy xs ≠ 0 := by
  unfold tokenHash
  generalize wy 0 _ = x
  bv_decide

-- qwen4/qwen4_loop.zig:347-399. seed is digestAt(effectiveDepth),
-- incorporating adapter SHA and metadata. omegaBits is canonicalized.
def runtimeDigest (wy : Hash) (seed : Key) (omegaBits : BitVec 32) (ref rms : UInt8) :=
  wy seed (leBytes omegaBits ++ [ref,rms]) ||| 1

-- model.zig:1073-1077, qwen4/qwen4_prefix.zig:275-304.
-- Optional pick and bias are present exactly for positive streamed settings.
def gdnTag (wide : Bool) := if wide then "gdn-f32-state-v1" else "gdn-gate-f32-v1"
def layout (tag : String) (pick bias : Option (BitVec 32))
    (active : Option (BitVec 32 × Key)) (offload : Bool) : Bytes :=
  ascii tag ++ (pick.map (fun x => ascii "-pick" ++ hex x)).getD [] ++
  (bias.map (fun x => ascii "-cbias" ++ hex x)).getD [] ++
  (active.map (fun x => ascii ("-loop-v2-t" ++ toString x.1.toNat ++ "-") ++ hex x.2)).getD [] ++
  (if offload then ascii "-kvoff2" else [])

private theorem layout_stock (t : String) : layout t none none none false = ascii t := by
  simp [layout]
theorem adapter_example :
    layout (gdnTag true) none none (some (2,1)) false ≠
    layout (gdnTag true) none none (some (2,3)) false := by decide

-- disk_placement.zig:724-735,868-933. Input shard list already selected and sorted.
abbrev Stat := Key × BitVec 128
def statBytes (s : Stat) := leBytes s.1 ++ leBytes s.2
def fileBytes (name : Bytes) (st : Option Stat) : Bytes :=
  name ++ [0] ++ (match st with | none => [0] | some x => 1 :: statBytes x)
structure Model where
  path : Bytes
  config : Option Stat
  shards : List (Bytes × Option Stat)
  ngram : Option Stat
  overrides : Bytes
  yarn : Option UInt8
  tag : Bytes

def fingerprint (xx : Hash) (m : Model) :=
  xx 0x6b76636163686531 (m.path ++ (m.config.map statBytes).getD [] ++
    m.shards.flatMap (fun f => fileBytes f.1 f.2) ++ fileBytes (ascii "ngram_table.bin") m.ngram ++
    m.overrides ++ (m.yarn.map (fun f => [121,f])).getD [] ++ m.tag)

-- Equal metadata yields equal input even for different payloads.
def shardStat (payload : Bytes) (mtime : BitVec 128) : Stat :=
  (BitVec.ofNat 64 payload.length, mtime)
theorem metadata_alias (xx : Hash) (m : Model) (name : Bytes) (t : BitVec 128)
    (a b : Bytes) (eq : a.length = b.length) :
    fingerprint xx {m with shards := [(name,some (shardStat a t))]} =
    fingerprint xx {m with shards := [(name,some (shardStat b t))]} := by
  simp [shardStat,eq]

-- kv_disk_cache.zig:246-263, model_load/prefix_attach.zig:85-109.
-- Ownership invariant of a scanned tier, NOT a per-entry comparison.
structure Record where
  origin : Key
  entry : Entry
  cap : Option Nat

def plainScores (rs : List Record) (p : Tokens) (q : Quant) :=
  rs.zipIdx.map fun (r,i) => Score.mk (usable r.entry p q r.cap false) 0 i

theorem tier_hit {rs : List Record} {p : Tokens} {q : Quant} {root : Key}
    (scanned : ∀ r ∈ rs, r.origin = root)
    (hit : 0 < (best (plainScores rs p q)).effective) :
    ∃ r ∈ rs, r.origin = root ∧ r.entry.quant = q ∧
      (best (plainScores rs p q)).effective ≤ common r.entry.tokens p := by
  generalize hs : best (plainScores rs p q) = w at *
  have src := winner_source (plainScores rs p q) ⟨0,0,0⟩
  change best _ = _ ∨ best _ ∈ _ at src
  rw [hs] at src
  rcases src with rfl | mem
  · simp at hit
  obtain ⟨⟨r,i⟩,hm,rfl⟩ := List.mem_map.mp mem
  have hr : r ∈ rs := by
    have h := List.mem_map_of_mem (f := Prod.fst) hm
    simpa using h
  have ok := disk_bounds (e := r.entry) (p := p) (q := q) (c := r.cap) (h := false) hit
  exact ⟨r,hr,scanned r hr,ok.1,ok.2.2.2.2⟩


-- qwen4/qwen4_offload.zig:2016-2026,2095-2113. A partial page is
-- separately hydrated, never counted as a complete external-base page.
theorem page_split (n w : Nat) (hw : 0 < w) :
    (n+w-1)/w = n/w + (if n%w = 0 then 0 else 1) := by
  have h := Nat.mod_add_div n w
  have r := Nat.mod_lt n hw
  have l : n+w-1 = (n%w+w-1) + w*(n/w) := by omega
  rw [l, Nat.add_mul_div_left _ _ hw, Nat.add_comm]
  split
  · rw [Nat.div_eq_of_lt (by omega : n%w+w-1 < w)]
  · rw [Nat.div_eq_of_lt_le (by simpa using (show w ≤ n%w+w-1 by omega) :
          1*w ≤ n%w+w-1) (by omega : n%w+w-1 < (1+1)*w)]

-- kv_disk_restore.zig:364-376, kv_cache.zig:616,653-664,
-- tensor_pages.zig:5-24. With reserve zero and end=needed the min/max
-- pair gives roundToStep(needed). A stream on the engine bypasses paging.
def roundRows (n : Nat) := (n+255)/256*256
def grid (n : Nat) (parts : List Nat) : Bool :=
  parts.all fun b =>
    let size := min (2^64-1) (n*b)
    size ≤ 16384 || size % 16384 == 0

def seek (parts : List Nat) (n : Nat) : Nat → Nat
  | 0 => n
  | k+1 => if grid n parts then n else seek parts (n+256) k

private theorem seek_grid (bs : List Nat) (n k : Nat) (ok : grid (n+256*k) bs = true) :
    n ≤ seek bs n k ∧ seek bs n k ≤ n+256*k ∧ grid (seek bs n k) bs = true ∧
    seek bs n k % 256 = n % 256 := by
  induction k generalizing n with
  | zero => simpa [seek] using ok
  | succ k ih =>
    rw [seek]
    split
    · grind
    · have t := ih (n+256) (by rwa [show n+256+256*k = n+256*(k+1) by omega])
      exact ⟨by omega,by omega,t.2.2.1,by omega⟩

theorem page_capacity (bs : List Nat) (n : BitVec 32)
    (fit : ∀ b ∈ bs, ((n.toNat+16383)/16384*16384)*b ≤ 2^64-1) :
    let start := roundRows n.toNat
    let out := seek bs start (((n.toNat+16383)/16384*16384-start)/256)
    n.toNat ≤ out ∧ out < n.toNat + 16384 ∧ out % 256 = 0 ∧ grid out bs = true := by
  let stop := (n.toNat+16383)/16384*16384
  let start := roundRows n.toNat
  let k := (stop-start)/256
  have eq : start+256*k = stop := by unfold k start stop roundRows; omega
  have g : grid (start+256*k) bs = true := by
    rw [eq]
    simp only [grid,List.all_eq_true]
    intro b hb
    have small : min (2^64-1) (stop*b) = stop*b := Nat.min_eq_right (fit b hb)
    simp only [small]
    have dvd : 16384 ∣ stop*b := Nat.dvd_mul_right_of_dvd (Nat.dvd_mul_left _ _) _
    simp [Nat.mod_eq_zero_of_dvd dvd]
  have t := seek_grid bs start k g
  change n.toNat ≤ seek bs start k ∧ seek bs start k < n.toNat + 16384 ∧
    seek bs start k % 256 = 0 ∧ grid (seek bs start k) bs = true
  have a : n.toNat ≤ start ∧ start % 256 = 0 := by unfold start roundRows; omega
  have b : stop < n.toNat + 16384 := by unfold stop; omega
  exact ⟨by omega, by omega, by omega, t.2.2.1⟩

-- prefix_cache_types.zig:24,56,663-685. FNV mixes one u32 per multiply.
def digest (xs : Tokens) : Option Key :=
  if xs.length < 256 then none else
    some ((xs.take 256).foldl (fun h t => (h ^^^ t.zeroExtend 64) * 0x100000001b3)
      0xcbf29ce484222325)

theorem digest_agrees {xs ys : Tokens} (h : 256 ≤ common xs ys) :
    digest xs = digest ys ∧ digest xs ≠ none := by
  obtain ⟨a,b,t⟩ := (common_spec xs ys 256).mp h
  simp [digest,Nat.not_lt.mpr a,Nat.not_lt.mpr b,t]

-- A short diverging prompt evades both admission estimates at
-- prefix_cache_index.zig:975-1005 while the ordinary RAM offer is positive.
theorem short_match (tail : Tokens) :
    let p : Tokens := [1,2,3]
    let xs : Tokens := 1::2::4::tail
    digest p = none ∧ common xs p = 2 ∧ clamp (common xs p) p.length = 2 ∧
    (best [⟨common xs p,common xs p,7⟩]).idx = 7 := by
  simp [digest,common,clamp,best,offer]

-- Salvage of a damaged suffix, kv_disk_index.zig:1080-1105.
theorem salvage_prefix (valid n : Nat) (broken : valid < chunks n) :
    valid*1024 < n ∧ (valid*1024 % 1024 = 0) ∧
    (valid*1024 ≥ 512 ↔ valid > 0) := by unfold chunks at broken; omega

-- Plain disk advantage, kv_disk_types.zig:13 and prefix_cache_index.zig:661-673.
theorem advantage (d r : Nat) : (r < d ∧ d-r ≥ 256) ↔ d ≥ r+256 := by omega

-- For sorted covering checkpoints a single pre-clamped search computes
-- the same restore position as the full-match retry (not the same ranking).
theorem one_search (xs : List Nat) (sorted : xs.Pairwise (· ≤ ·)) (s p : Nat) :
    ramCp xs s p = highest (clamp s p) xs := by
  unfold ramCp clamp
  by_cases full : s = p ∧ s > 1
  · by_cases last : highest s xs = s
    · grind
    have a := highest_valid s xs
    have b := highest_valid (s-1) xs
    have lo : highest s xs ≤ highest (s-1) xs := by
      rcases a.2 with z | mem
      · omega
      · exact highest_max _ _ _ sorted mem (by omega)
    have hi : highest (s-1) xs ≤ highest s xs := by
      rcases b.2 with z | mem
      · omega
      · exact highest_max _ _ _ sorted mem (by omega)
    grind
  · grind

-- A score function with one entry per eligible disk record.
theorem longest_plain {rs : List Record} {r : Record} (p : Tokens) (q : Quant)
    (h : r ∈ rs) :
    usable r.entry p q r.cap false ≤ (best (plainScores rs p q)).effective := by
  have mem : r ∈ rs.zipIdx.map Prod.fst := by simpa using h
  obtain ⟨⟨x,i⟩,hx,he⟩ := List.mem_map.mp mem
  change x = r at he
  subst x
  have t := winner_max (plainScores rs p q) ⟨0,0,0⟩
    ⟨usable r.entry p q r.cap false,0,i⟩ (.inr (List.mem_map.mpr ⟨(r,i),hx,rfl⟩))
  unfold best
  unfold dominates at t
  simp only at t
  omega
end PrefixSoundness
