#!/usr/bin/env python3
"""Synthetic experiment: sound (kana reading) and image (visual tags)
as additional recall indexes, alongside surface text.

Motivation (2026-12-11 discussion): compressed memory ideally should
not depend on morphology/language, yet humans often remember by sound
or image. This tests whether phonetic/visual cues surface memories
that text search misses (homophones, vague visual recollection).

Synthetic data only. Run: python3 2026-12-12-sound-image-index.py
"""
import math

# text, reading (kana), visual tags, salience
MEMORIES = [
    ("港で夕景の写真を撮った", "みなとでゆうけいのしゃしんをとった",
     ("orange-sky", "sea", "silhouette"), 0.8),
    ("幹事を引き受けた会合の日程を決めた", "かんじをひきうけたかいごうのにっていをきめた",
     ("calendar", "desk"), 0.6),
    ("漢字の成り立ちの本を読んだ", "かんじのなりたちほんをよんだ",
     ("book", "ink"), 0.7),
    ("橋の上から川の流れを見た", "はしのうえからかわのながれをみた",
     ("bridge", "river", "blue"), 0.75),
    ("箸の持ち方を直された", "はしのもちかたをなおされた",
     ("chopsticks", "table"), 0.5),
    ("山小屋で星空を眺めた", "やまごやでほしぞらをながめた",
     ("stars", "dark-blue", "mountain"), 0.85),
    ("駅前で待ち合わせた", "えきまえでまちあわせた",
     ("station", "crowd"), 0.55),
]


def ngrams(s, n=2):
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def recall(cue_text="", cue_kana="", cue_visual=(), use_sound=True,
           use_visual=True, limit=3):
    scored = []
    for text, reading, visual, salience in MEMORIES:
        score = 0.0
        if cue_text:
            score += jaccard(ngrams(cue_text), ngrams(text))
        if use_sound and cue_kana:
            score += jaccard(ngrams(cue_kana), ngrams(reading))
        if use_visual and cue_visual:
            score += jaccard(set(cue_visual), set(visual))
        scored.append((score * (0.5 + salience), text))
    return sorted(scored, reverse=True)[:limit]


def show(title, results):
    print(f"\n== {title} ==")
    for score, text in results:
        print(f"  {score:.3f}  {text}")


if __name__ == "__main__":
    # 1. Homophone cue: only the sound "かんじ" is remembered.
    show("sound cue only: かんじ (text index cannot use this)",
         recall(cue_kana="かんじ"))
    # 2. Vague visual cue: orange sky over the sea, no words.
    show("visual cue only: orange-sky + sea",
         recall(cue_visual=("orange-sky", "sea")))
    # 3. Text cue baseline.
    show("text cue: 写真", recall(cue_text="写真"))
    # 4. Ablation: sound cue with sound index disabled -> nothing.
    show("ablation: かんじ with sound index OFF",
         recall(cue_kana="かんじ", use_sound=False))
    # 5. Combined weak cues: fragmentary sound + one visual tag.
    show("weak combined: はし + river",
         recall(cue_kana="はし", cue_visual=("river",)))
