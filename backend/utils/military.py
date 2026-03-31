import re
from typing import Optional, Dict, List

# Military grade → classification mapping
GRADE_PATTERNS: Dict[str, str] = {
    # Generales
    r"Gral\.\s*Div\.": "General",
    r"Gral\.\s*Bgda\.": "General",
    r"Gral\.\s*Brig\.": "General",
    r"General\s+de\s+División": "General",
    r"General\s+Brigadier": "General",

    # Jefes
    r"Cor\.(?!\s*(?:M\.G\.|I\.C\.E\.|Inf\.))?": "Jefe",
    r"Coronel": "Jefe",
    r"Cor\.\s+(?:M\.G\.|I\.C\.E\.|Inf\.|E\.M\.)": "Jefe",
    r"Tte\.\s*Cor\.": "Jefe",
    r"Teniente\s+Coronel": "Jefe",
    r"Myr\.": "Jefe",
    r"Mayor\b": "Jefe",

    # Oficiales
    r"Cap\.\s*1/o\.": "Oficial",
    r"Cap\.\s*2/o\.": "Oficial",
    r"Capitán": "Oficial",
    r"Tte\.(?!\s*Cor\.)": "Oficial",
    r"Teniente\b": "Oficial",
    r"Sbtte\.": "Oficial",
    r"Subteniente": "Oficial",

    # Tropa
    r"Sgto\.\s*1/o\.": "Tropa",
    r"Sgto\.\s*2/o\.": "Tropa",
    r"Sargento\s+Primero": "Tropa",
    r"Sargento\s+Segundo": "Tropa",
    r"Cabo\b": "Tropa",
    r"Sld\.": "Tropa",
    r"Soldado\b": "Tropa",
}

def classify_military_grade(grade: str) -> Optional[str]:
    """Classify a military grade string into: General, Jefe, Oficial, Tropa."""
    if not grade:
        return None
    grade = grade.strip()
    for pattern, classification in GRADE_PATTERNS.items():
        if re.search(pattern, grade, re.IGNORECASE):
            return classification
    return "Otro"

def extract_grade_components(grade: str) -> Dict[str, str]:
    """Extract base grade and specialty from a grade string like 'Cap. 1/o. Inf.'"""
    parts = grade.strip().split()
    return {
        "raw": grade,
        "classification": classify_military_grade(grade),
        "tokens": parts,
    }

def normalize_grade(grade: str) -> str:
    """Normalize common abbreviations."""
    replacements = {
        "Sgto.": "Sargento",
        "Cabo": "Cabo",
        "Sld.": "Soldado",
        "Tte.": "Teniente",
        "Cap.": "Capitán",
        "Myr.": "Mayor",
        "Cor.": "Coronel",
        "Gral.": "General",
        "Sbtte.": "Subteniente",
    }
    for abbr, full in replacements.items():
        grade = grade.replace(abbr, full)
    return grade

def detect_annex_label(text: str) -> Optional[str]:
    """Detect annex label from document title text."""
    patterns = [
        r'Anexo\s+"?([A-Z])"?',
        r'Anexo\s+([A-Z])\.',
        r'ANEXO\s+"?([A-Z])"?',
    ]
    for p in patterns:
        m = re.search(p, text)
        if m:
            return m.group(1)
    return None

def detect_unit_from_text(text: str) -> Optional[str]:
    """Extract unit name from text like '(Jfa. Rgnl. Sv. Trans. IV R.M.)'"""
    m = re.search(r'\(([^)]+)\)', text)
    if m:
        return m.group(1).strip()
    # Try parenthesis-less patterns
    unit_patterns = [
        r'(Jfa\. Rgnl\. Sv\. [^\n]+)',
        r'(C\.G\. IV R\.M\.)',
        r'(U\.E\.P\. No\. \d+)',
        r'(Gpo\. [^\n\.]+)',
        r'(4/a\. S\.R\.C\.E\.)',
    ]
    for p in unit_patterns:
        m = re.search(p, text)
        if m:
            return m.group(1).strip()
    return None

COLUMN_ALIASES = {
    "no": ["no.", "no", "número", "num", "n°", "#"],
    "grado": ["grado", "empleo", "grad.", "rango"],
    "nombre": ["nombre", "name", "nombres", "nombre completo"],
    "unidad": ["unidad", "unit", "área", "sección", "dependencia"],
    "firma": ["firma", "signature", "enterado"],
    "calificacion_final": ["calif. final", "calificación final", "nota final", "cal. final"],
    "eval_teorica": ["eval. teórica", "30 % eval. teórica", "evaluación teórica"],
    "eval_practica": ["40 % eval. práctica", "evaluación práctica", "eval. práctica"],
    "prom_trabajo": ["30 % prom. trab.", "prom. trabajo", "participación"],
}

def normalize_column_name(raw: str) -> str:
    """Map a raw column header to a canonical name."""
    raw_lower = raw.lower().strip()
    for canonical, aliases in COLUMN_ALIASES.items():
        if raw_lower in aliases or raw_lower == canonical:
            return canonical
    return raw_lower.replace(" ", "_").replace(".", "").replace("/", "_")
