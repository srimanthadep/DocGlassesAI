"""Turns ACI-Bench notes (plain text) into JSON notes with five fields.

Source: https://github.com/wyim/aci-bench (CC BY 4.0, Yim et al., Scientific Data 2023)
Run:    python prepare_data.py      -> writes data/train.jsonl, data/valid.jsonl, data/test.jsonl
"""
import collections, csv, io, json, re, urllib.request
from pathlib import Path

FIELDS = ["chief_complaint", "history", "medications", "assessment", "plan"]
EMPTY = "Not documented"

SECTION_MAP = {
    "CHIEF COMPLAINT": "chief_complaint", "CC": "chief_complaint",
    "HISTORY OF PRESENT ILLNESS": "history", "HPI": "history", "SUBJECTIVE": "history",
    "MEDICAL HISTORY": "history", "PAST MEDICAL HISTORY": "history", "PAST HISTORY": "history",
    "SURGICAL HISTORY": "history", "PAST SURGICAL HISTORY": "history",
    "SOCIAL HISTORY": "history", "FAMILY HISTORY": "history", "BIRTH HISTORY": "history",
    "MEDICATIONS": "medications", "CURRENT MEDICATIONS": "medications",
    "ASSESSMENT": "a_and_p", "IMPRESSION": "a_and_p",      # these three are split further below
    "ASSESSMENT AND PLAN": "a_and_p", "PLAN": "a_and_p",
    "INSTRUCTIONS": "plan", "ORDERS": "plan",
    # Real headings that we drop because the five-field format has no slot for them:
    "ALLERGIES": None, "REVIEW OF SYSTEMS": "ros", "REVIEW OF SYMPTOMS": "ros",  # ros = fallback
    "PHYSICAL EXAM": None, "PHYSICAL EXAMINATION": None, "EXAM": None, "VITALS": None,
    "VITALS REVIEWED": None, "RESULTS": None, "PROCEDURE": None,
}
LABEL = re.compile(r"^(Medical Reasoning|Medical Treatment|Additional Testing|Specialist Referrals?|"
                   r"Patient Education and Counseling|Patient Agreements|Follow[- ]?up)\s*:\s*(.*)$", re.I)


def split_sections(note):
    """Return [(heading, body)] using the ALL-CAPS headings of ACI-Bench."""
    out, head, body = [], None, []
    for line in note.splitlines():
        key = line.strip().rstrip(":").strip()
        if key.upper().startswith("PHYSICAL EXAM"): key = "PHYSICAL EXAM"
        if key in SECTION_MAP:
            if head: out.append((head, "\n".join(body)))
            head, body = key, []
        else:
            body.append(line)
    if head: out.append((head, "\n".join(body)))
    return out


def end_dot(line):
    return line if line[-1] in ".:;,?!" else line + "."


def clean(text):
    """Remove bullets and line breaks."""
    lines = [re.sub(r"^\s*[•\-]\s*", "", l).strip() for l in text.splitlines()]
    return re.sub(r"\s+", " ", " ".join(end_dot(l) for l in lines if l)).strip()


def split_a_and_p(text):
    """'Medical Reasoning' lines -> assessment; treatment/testing/etc. -> plan.
    The problem title ('1. Hypertension.') is kept in both. Returns None if unlabelled."""
    lines = [re.sub(r"^\s*[•\-]\s*", "", l).strip() for l in text.splitlines() if l.strip()]
    if not any(LABEL.match(l) for l in lines):
        return None
    assess, plan, title, titled = [], [], "", False
    for l in lines:
        m = LABEL.match(l)
        if not m:
            if len(l.split()) <= 12:              # a short unlabelled line is a problem title
                title, titled = end_dot(re.sub(r"^\d+[.)]\s*", "", l)), False
                assess.append(title)
            else:                                 # a long one is a summary sentence
                assess.append(l)
            continue
        label, body = m.group(1).lower(), m.group(2).strip()
        if not body or label == "patient agreements":   # boilerplate sentence, not content
            continue
        if label == "medical reasoning":
            assess.append(body)
        else:
            if title and not titled:
                plan.append(title); titled = True
            plan.append(body)
    return " ".join(assess), " ".join(plan)


DRUGS = """accutane advair albuterol alavert aldactone allopurinol alvesco amiodarone amlodipine amoxicillin
aspirin atenolol atorvastatin azithromycin benicar brilinta bumex buspar carvedilol celebrex cialis cisplatin
claritin clindamycin colchicine coreg coumadin cozaar crestor cymbalta dexamethasone digoxin doxycycline eliquis
epipen etoposide excedrin farxiga finasteride flexeril flomax flonase flovent fluocinonide fluoxetine furosemide
gabapentin glimepiride glipizide humira hydrochlorothiazide hydrocodone ibuprofen insulin januvia jardiance keflex
keppra lactulose lantus lasix levothyroxine lexapro lipitor lisinopril losartan lyrica meclizine meloxicam metformin
methotrexate metoprolol miralax mobic montelukast motrin naltrexone naproxen nexium norvasc olmesartan omeprazole
oxycodone ozempic paxil penicillin pepcid percocet plavix prednisone prilosec proair propranolol protonix prozac
singulair simvastatin spironolactone sumatriptan synthroid testosterone topamax toprol torsemide tramadol tretinoin
trazodone tylenol acetaminophen ultram unithroid valtrex ventolin warfarin wixela xanax xarelto xeljanz zofran
zoloft zyrtec advil aleve bentyl cardura clobetasol coq10 demerol elavil epiduo fentanyl fosamax guaifenesin
imitrex lortab melatonin naprosyn neurontin progesterone robaxin symbicort taxol""".split()
DOSE = (r"(?:\s+\d[\d.,/]*\s?(?:mg|mcg|milligrams?|units?|g|ml|%))?"
        r"(?:\s+(?:tablets?|inhaler|cream|gel))?"
        r"(?:\s+(?:once|twice|three times|\d times|every \d+ hours|nightly|daily|weekly|as needed)"
        r"(?:\s+(?:a|per) (?:day|week)|\s+daily|\s+weekly)?)?")
DRUG_RE = re.compile(r"\b(?:" + "|".join(DRUGS) + r")\b" + DOSE, re.I)
NOT_TAKING = re.compile(r"allerg|discontinu|\bstop|avoid|declin|denies|never|not (?:been )?tak|hold off", re.I)
ACTION = re.compile(r"\b(?:will|recommend\w*|order\w*|prescri\w*|refer\w*|follow[- ]?up|start|continue|"
                    r"advised|encouraged|discussed|counsel\w*|schedule\w*|return|reviewed)\b", re.I)
NEW_RX = re.compile(r"initiat|\bstart|prescri|recommend|\badd\b|place (?:him|her)|\btry\b", re.I)
CURRENT = re.compile(r"continu|current|taking|takes|remain|on (?:her|his|their)\b|increase|decrease|refill", re.I)


def mine_medications(history, a_and_p):
    """Used only when a note has no MEDICATIONS section: collect the drugs the note itself says
    the patient already takes. New prescriptions stay in `plan`."""
    found = {}
    for source, needs_cue in ((history, False), (a_and_p, True)):
        # split into sentences, and split "increase A and initiate B" into two clauses
        for sent in re.split(r"(?<=[.;])\s+|\s+and\s+(?=(?:initiate|start|add|prescribe)\b)", source):
            if NOT_TAKING.search(sent) or NEW_RX.search(sent) or (needs_cue and not CURRENT.search(sent)):
                continue
            for m in DRUG_RE.finditer(sent):
                text = m.group(0).strip()
                name = text.split()[0].lower()
                if len(text) > len(found.get(name, "")):    # keep the most detailed mention
                    found[name] = text
    return ", ".join(found.values()) + "." if found else ""


def note_to_json(note):
    """ACI-Bench note (plain text) -> dict with exactly the five required fields."""
    parts, a_and_p_text = collections.defaultdict(list), []
    for head, body in split_sections(note):
        target = SECTION_MAP[head]
        if target is None or not body.strip():
            continue
        if target == "a_and_p":
            a_and_p_text.append(clean(body))
            pair = split_a_and_p(body)
            if pair:
                parts["assessment"].append(pair[0]); parts["plan"].append(pair[1])
            elif head == "ASSESSMENT AND PLAN":     # merged and unlabelled: decide per sentence
                for sent in re.split(r"(?<=[.;])\s+", clean(body)):
                    parts["plan" if ACTION.search(sent) else "assessment"].append(sent)
            else:
                parts["plan" if head == "PLAN" else "assessment"].append(clean(body))
        else:
            parts[target].append(clean(body))
    out = {f: " ".join(p for p in parts[f] if p).strip() for f in FIELDS}
    if not out["history"]:                      # a few notes only have a review of systems
        out["history"] = " ".join(parts["ros"])
    if not out["medications"]:
        out["medications"] = mine_medications(out["history"], " ".join(a_and_p_text))
    if not out["chief_complaint"]:              # a few notes have no CHIEF COMPLAINT heading
        m = re.search(r"(?:evaluation of|complain\w* of|presents? (?:today )?(?:for|with)) ([^.]+)\.", out["history"])
        out["chief_complaint"] = (m.group(1)[0].upper() + m.group(1)[1:] + ".") if m else ""
    return {f: out[f] or EMPTY for f in FIELDS}


COMMIT = "b909b2bb9cf1d19de08df15cddde7bd0179665e4"
URL = f"https://raw.githubusercontent.com/wyim/aci-bench/{COMMIT}/data/challenge_data/"
SPLITS = {"train": ["train.csv", "clef_taskC_test3.csv"],
          "valid": ["valid.csv"],
          "test": ["clinicalnlp_taskB_test1.csv", "clinicalnlp_taskC_test2.csv"]}

if __name__ == "__main__":
    out = Path(__file__).parent / "data"
    out.mkdir(exist_ok=True)
    for split, names in SPLITS.items():
        rows = []
        for name in names:
            text = urllib.request.urlopen(URL + name).read().decode("utf-8")
            for r in csv.DictReader(io.StringIO(text, newline="")):
                rows.append({"id": r["encounter_id"], "dialogue": r["dialogue"].strip(), "note": note_to_json(r["note"])})
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(split, len(rows))
