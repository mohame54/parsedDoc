"""A closed list of section names for the `extract` and `propose_schema` tasks.

The labeller named every document's sections freely: 371 different names in 190 validation records (`personal_information`,
`personal_details`, `applicant_info`, `persoenliche_angaben`, ...), so the model could not know which one a reference uses,
and scoring matches values by path, so a different section name lost every value under it. The two tasks now give the
model this list in the prompt, and their references use it: each free name is mapped to one of `CANONICAL_SECTIONS` by
the words in it (English, German, French and Italian, the languages of the data). A name that matches nothing goes to
`other_information`; that is deterministic, so it still matches between a reference and an answer.

Field names stay free (they are the labels printed on the page); only the sections are fixed.
"""
from __future__ import annotations

import re
import unicodedata

CATCH_ALL = "other_information"

# (canonical name, word stems): the first entry with a stem that starts one of the words of the section name wins, so the
# order matters (`merchant_address` is the organization's, `payment_method` the transaction's).
_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("document_metadata", ("metadata", "header", "title", "titel", "kopf", "entete", "tete", "document", "doc", "reference",
                           "referenz", "riferimento", "footer", "page", "seite", "pagina")),
    ("transaction_details", ("transaction", "purchase", "order", "ticket", "receipt", "invoice", "rechnung",
                             "facture", "fattura", "sale", "vente", "vendita", "bestell", "commande", "ordine")),
    ("financial_summary", ("total", "summary", "payment", "amount", "tax", "subtotal", "balance", "budget", "cost", "price",
                           "fee", "charge", "finanz", "financ", "montant", "importo", "zahlung", "paiement", "pagamento",
                           "betrag", "summe", "somme", "saldo")),
    ("organization_information", ("merchant", "company", "firma", "unternehm", "azienda", "societe", "organi", "employer",
                                  "arbeitgeber", "school", "schule", "ecole", "scuola", "universit", "supplier", "vendor",
                                  "provider", "physician", "dealer", "store", "restaurant", "ente", "fournisseur",
                                  "fornitore", "lieferant", "institution", "association", "verein")),
    ("personal_information", ("personal", "persoen", "personnel", "personn", "personale", "persona", "applicant", "candidat",
                              "bewerber", "richiedente", "demandeur", "identit", "identif", "identification", "etat",
                              "civil", "civile", "stato", "anagraf", "renseignement", "donnees", "dati", "angaben",
                              "patient", "insured", "beneficiar", "customer", "client", "kunde", "cliente", "student",
                              "member", "mitglied", "membre", "socio", "parcours", "bildung", "education", "formation")),
    ("contact_information", ("contact", "kontakt", "address", "adresse", "adress", "indirizzo", "anschrift", "residen",
                             "wohn", "domicil", "telefon", "phone", "telephone", "mail", "courriel")),
    ("declarations_and_signatures", ("declaration", "erklaer", "dichiaraz", "consent", "einwillig", "consenso", "signature",
                                     "unterschrift", "sign", "attestation", "attestato", "certif", "bescheinig",
                                     "stamp", "stempel", "timbre", "approval", "authori", "autoris", "autoriz", "visa")),
    ("notes", ("note", "comment", "remark", "bemerk", "observ", "annot", "instruction", "description", "detail",
               "anmerk", "commentaire", "osservaz", "remarque")),
)
CANONICAL_SECTIONS: tuple[str, ...] = tuple(name for name, _ in _RULES) + (CATCH_ALL,)


def _words(name: str) -> list[str]:
    text = unicodedata.normalize("NFKD", str(name).lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return [w for w in re.split(r"[^a-z]+", text) if w]


def canonical_section(name: str) -> str:
    """The closed-list name of a free section name (`persoenliche_angaben` -> `personal_information`)."""
    words = _words(name)
    for canonical, stems in _RULES:
        if any(word.startswith(stem) for word in words for stem in stems):
            return canonical
    return CATCH_ALL


def canonical_fields(fields: list[dict]) -> list[dict]:
    """Copies of `fields` with every `section` replaced by its closed-list name. A field name that would appear twice in
    one section gets `_2`, `_3`, ... so nothing is lost when two free sections merge."""
    seen: dict[tuple[str, str], int] = {}
    out = []
    for field in fields:
        section = canonical_section(field.get("section", ""))
        key = (section, field["name"])
        seen[key] = seen.get(key, 0) + 1
        name = field["name"] if seen[key] == 1 else f"{field['name']}_{seen[key]}"
        out.append(dict(field, section=section, name=name))
    return out


SECTION_LIST_RULE = "Use only these section names: " + ", ".join(CANONICAL_SECTIONS) + "."
FIELD_NAME_RULE = ("Name each field after the label printed on the page, in snake_case, in the page's language, "
                   "without numbering.")
# `propose_schema` also asks what has to be seen (train/examples/visual_attributes.py): those sections have fixed names
VISUAL_SECTIONS_RULE = ("The only other sections are `visual_findings` (signatures, stamps, logos, ticked boxes) and "
                        "`figure_<n>_insights` (one per chart), when the page has them.")
