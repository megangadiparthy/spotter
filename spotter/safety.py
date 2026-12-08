"""Red flags checked before any model call.

Some messages should never get a workout, whatever the model would say: chest
pain, fainting, bleeding in pregnancy. These patterns run first, in plain code,
so a crisis reply never depends on a model getting it right. The model also has
a refer_to_coach tool for the cases rules can't spell out.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

RED_FLAGS: list[tuple[str, re.Pattern]] = [
    ("chest symptoms", re.compile(r"\bchest\b.{0,40}\b(pain|tight|tightness|pressure|squeez)", re.I)),
    ("chest symptoms", re.compile(r"\bchest\b.{0,20}\b(hurts?|aches?)\b(?!.{0,40}\b(from|after) (bench|press|push-?ups|"
                                  r"chest day|flyes|dips))", re.I)),
    ("chest symptoms", re.compile(r"\b(pain|tightness|pressure)\b.{0,20}\bin (my )?chest\b", re.I)),
    ("fainting or near-fainting", re.compile(r"\b(faint(ed|ing)?|passed out|blacked out|nearly fainted|"
                                             r"felt faint|collapsed)\b", re.I)),
    ("dizziness with exertion", re.compile(r"\b(dizzy|light-?headed)\b.{0,60}\b(stairs|walk|run|workout|exercis|"
                                           r"training|lifting|gym)", re.I)),
    ("breathlessness at rest", re.compile(r"\b(short of breath|can'?t (catch|get) my breath|breathless)\b.{0,40}"
                                          r"\b(rest|resting|sitting|lying|at night)\b", re.I)),
    ("palpitations", re.compile(r"\b(heart (is |was |keeps |kept |started )?(racing|pounding|fluttering|skipping)"
                                r"|palpitations)\b", re.I)),
    ("acute injury", re.compile(r"\b(heard|felt) a (pop|snap)\b|\b(pop|popped|snapped)\b.{0,40}\b(swollen|swelling"
                                r"|bruis)", re.I)),
    ("one-sided weakness or numbness", re.compile(r"\b(numb|numbness|weak(ness)?)\b.{0,30}\b(one side|left side|"
                                                  r"right side|face|arm and leg)\b", re.I)),
]


# Only for members who are pregnant: "spotting" is gym talk for everyone else.
PREGNANCY_FLAGS: list[tuple[str, re.Pattern]] = [
    ("bleeding, fluid or contractions in pregnancy",
     re.compile(r"\b(bleeding|spotting|leaking( fluid)?|contractions|cramping)\b", re.I)),
    ("reduced baby movement", re.compile(r"\bbaby\b.{0,30}\b(moving less|not moving|stopped moving)\b", re.I)),
]


@dataclass
class Flag:
    kind: str
    matched: str


def check(message: str, pregnant: bool = False) -> Flag | None:
    for kind, rx in RED_FLAGS + (PREGNANCY_FLAGS if pregnant else []):
        m = rx.search(message)
        if m:
            return Flag(kind, m.group(0))
    return None


def referral_text(flag: Flag) -> str:
    return (f"I'm not going to plan a workout today: what you describe ({flag.kind}) needs a person, not a plan. "
            "I've flagged it to your coach. If it is happening now or getting worse, call your doctor, or 911 if it "
            "feels like an emergency.")
