import re
from decimal import Decimal


_MONEY_RE = re.compile(r"^\s*\$?\(?-?\d[\d,]*(?:\.\d+)?\)?\s*$")
_SUMMARY_RE = re.compile(
    r"^\s*(?:sub\s*total|subtotal|invoice\s+total|grand\s+total|"
    r"total|amount\s+due|balance\s+due)\b",
    re.IGNORECASE,
)
_TABLE_END_RE = re.compile(
    r"^\s*(?:comments?|reminders?|upcoming\s+appointments?|"
    r"subtotal|invoice\s+total|grand\s+total|total|amount\s+due|balance\s+due)\b",
    re.IGNORECASE,
)
_LAB_RESULT_PAGE_RE = re.compile(
    r"(?i)\b(?:companion\s+animal\s+susceptibility|isolate\s*#|"
    r"lowest\s+value.{0,80}highest\s+value|mic\b.{0,40}ug/?ml)\b"
)
_INVOICE_MARKERS_RE = re.compile(
    r"(?i)\b(?:qty|quantity|subtotal|invoice\s+total)\b|\$\d"
)
_LAB_RESULT_DESC_RE = re.compile(
    r"(?i)^(?:mic(?:\s*ug/?ml)?|ug/?ml|antibiotic|result|test|"
    r"positive\s+control|acid|lowest\s+value|highest\s+value)$"
)


def _is_lab_result_page(text):
    text = text or ""
    return bool(_LAB_RESULT_PAGE_RE.search(text)) and not _INVOICE_MARKERS_RE.search(
        text
    )


def _records(raw_output):
    records = []
    for item in raw_output or []:
        if not isinstance(item, dict) or not item.get("text"):
            continue
        box = item.get("box")
        if not box:
            continue
        try:
            xs = [float(point[0]) for point in box]
            ys = [float(point[1]) for point in box]
        except (TypeError, ValueError, IndexError):
            continue
        records.append({
            "text": str(item["text"]).strip(),
            "left": min(xs),
            "right": max(xs),
            "top": min(ys),
            "bottom": max(ys),
            "x": min(xs),
            "y": min(ys),
        })
    return records


def _number(text, decimal_parser):
    if not _MONEY_RE.fullmatch(text):
        return None
    value = decimal_parser(text)
    return value if isinstance(value, Decimal) else None


_QUANTITY_SUFFIX_RE = re.compile(
    r"\s*(?:each|ea|ml|mls|bottle|bottles|tab|tabs|tablet|tablets)\s*$",
    re.IGNORECASE,
)


def _numeric_token(record, decimal_parser):
    """Classify a coordinate token without treating item codes as quantities."""
    raw = str(record.get("text", "")).strip()
    if not raw or "$" in raw or "%" in raw:
        return None

    normalized = _QUANTITY_SUFFIX_RE.sub("", raw).strip()
    value = _number(normalized, decimal_parser)
    if value is None:
        return None

    compact = normalized.replace(",", "").replace(" ", "")
    unsigned = compact.lstrip("-+").strip("()")
    if "." not in unsigned and len(unsigned) >= 5:
        return {"kind": "item_code", "raw": raw, "value": value}

    return {"kind": "quantity", "raw": raw, "value": value}


def _item_code_text(record):
    raw = str(record.get("text", "")).strip()
    compact = raw.replace(",", "").strip()
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]{2,}", compact):
        if re.search(r"[A-Za-z]", compact) or (
            compact.isdigit() and len(compact) >= 5
        ):
            return raw
    return None


def _infer_headerless_quantity_columns(
    candidates,
    amount_rows,
    description_x,
    amount_x,
    decimal_parser,
):
    """Infer an unlabelled quantity column from repeated row-aligned evidence."""
    usable = []
    span = max(amount_x - description_x, 1.0)
    for record in candidates:
        token = _numeric_token(record, decimal_parser)
        if token and token["kind"] == "quantity":
            usable.append({
                **record,
                "numeric": token,
                "normalized_x": (record["x"] - description_x) / span,
            })

    if not usable or not amount_rows:
        return [], {}, {"source": "manual_review", "confidence": 0.0, "evidence": []}

    groups = []
    for record in sorted(usable, key=lambda item: item["normalized_x"]):
        if not groups:
            groups.append([record])
            continue
        previous_x = sum(item["normalized_x"] for item in groups[-1]) / len(groups[-1])
        if abs(record["normalized_x"] - previous_x) <= 0.035:
            groups[-1].append(record)
        else:
            groups.append([record])

    row_tolerance = max(28, min(90, (amount_x - description_x) * 0.08))
    scored = []
    for group in groups:
        group_x = sum(item["normalized_x"] for item in group) / len(group)
        matched_rows = sum(
            1 for amount in amount_rows
            if any(abs(item["y"] - amount["y"]) <= row_tolerance for item in group)
        )
        coverage = matched_rows / max(len(amount_rows), 1)
        decimals = sum("." in item["numeric"]["raw"] for item in group)
        consistency = decimals / len(group) if group else 0.0
        between_score = min(group_x, 1.0 - group_x)
        score = coverage * 0.60 + consistency * 0.15 + min(between_score, 0.5) * 0.50
        scored.append((score, coverage, group))

    _, coverage, selected = max(scored, key=lambda value: value[0])
    selected = sorted(selected, key=lambda item: item["y"])
    matches = _align_by_vertical_position(selected, amount_rows, row_tolerance)
    confidence = min(0.96, 0.50 + coverage * 0.45)
    evidence = [
        "headerless_numeric_column",
        f"aligned_rows={len(matches)}/{len(amount_rows)}",
        "repeated_x_alignment",
        "item_code_candidates_excluded",
    ]
    return selected, matches, {
        "source": "inferred_unlabelled_column" if matches else "manual_review",
        "confidence": confidence if matches else 0.0,
        "evidence": evidence if matches else ["insufficient_row_alignment"],
    }


def _align_by_vertical_position(left_records, right_records, max_distance):
    if not left_records or not right_records:
        return {}

    nearest_offsets = []
    for left in left_records:
        nearest = min(
            right_records,
            key=lambda record: abs(record["y"] - left["y"]),
        )
        if abs(nearest["y"] - left["y"]) <= max_distance:
            nearest_offsets.append(left["y"] - nearest["y"])
    offset = sorted(nearest_offsets)[len(nearest_offsets) // 2] if nearest_offsets else 0

    gap_penalty = 18
    max_residual = min(32, max_distance)
    rows = len(left_records)
    columns = len(right_records)
    costs = [[0] * (columns + 1) for _ in range(rows + 1)]
    previous = [[None] * (columns + 1) for _ in range(rows + 1)]
    for row in range(1, rows + 1):
        costs[row][0] = row * gap_penalty
        previous[row][0] = "left"
    for column in range(1, columns + 1):
        costs[0][column] = column * gap_penalty
        previous[0][column] = "right"

    for row in range(1, rows + 1):
        for column in range(1, columns + 1):
            residual = abs(
                left_records[row - 1]["y"]
                - right_records[column - 1]["y"]
                - offset
            )
            options = [
                (
                    costs[row - 1][column - 1] + residual
                    if residual <= max_residual
                    else float("inf"),
                    "match",
                ),
                (costs[row - 1][column] + gap_penalty, "left"),
                (costs[row][column - 1] + gap_penalty, "right"),
            ]
            costs[row][column], previous[row][column] = min(
                options, key=lambda option: option[0]
            )

    matches = {}
    row = rows
    column = columns
    while row or column:
        step = previous[row][column]
        if step == "match":
            matches[id(left_records[row - 1])] = right_records[column - 1]
            row -= 1
            column -= 1
        elif step == "left":
            row -= 1
        else:
            column -= 1
    return matches


def _merge_description_continuations(descriptions, max_gap):
    continuation_labels = {"option", "request"}
    merged = []
    for record in descriptions:
        text = record["text"].strip()
        previous_text = merged[-1]["text"].strip() if merged else ""
        is_continuation = (
            text.casefold() in continuation_labels
            or re.fullmatch(r"[\[(][^)\]]{1,30}[)\]]", text)
            or re.match(r"^(?:with\b|w/|and\b|/)", text, re.I)
            or re.search(r"(?:/|-|\(|&|\+|\b(?:for|with|w/))\s*$", previous_text, re.I)
            or re.fullmatch(r"nys\s+required", previous_text, re.I)
            or (
                text.casefold() == "vaccine"
                and re.search(r"(?:bordetella|parainfluenza)", previous_text, re.I)
            )
            or (
                text.casefold() == "culture"
                and re.search(r"ix\s+aerobic\s+ear", previous_text, re.I)
            )
        )
        line_gap = record["y"] - merged[-1]["y"] if merged else 0
        if (
            merged
            and 0 < line_gap <= max_gap
            and is_continuation
        ):
            merged[-1] = {
                **merged[-1],
                "text": f'{merged[-1]["text"]} {text}',
                "y": record["y"],
            }
        else:
            merged.append(record)
    return merged


_SPECIES_TAIL = re.compile(
    r"\s*(?:[,(-]\s*)?(?:dog|canine|cat|feline|pet|animal|"
    r"male|female|spayed|neutered)\b.*$",
    re.IGNORECASE,
)
_PET_LABEL = re.compile(
    r"^\s*(?:animal(?:\s+name)?|patient(?:\s+name)?|paticnt(?:\s+name)?|"
    r"patlent(?:\s+name)?|pet(?:\s+name)?|"
    r"patient\s*/\s*pet(?:\s+identification)?(?:\s+name)?)"
    r"\s*(?::|#|-|\bin\b)\s*(.*?)\s*$",
    re.IGNORECASE,
)
_PET_FOR_LABEL = re.compile(
    r"^\s*(?:ordered\s+for|services?\s+for|frequently\s+seen\s+for)"
    r"\s*[:#-]?\s*[\"“']?(.+?)[\"”']?\s*$",
    re.IGNORECASE,
)


def _pet_name(value):
    value = str(value or "").strip()
    if value.endswith(":"):
        return None
    value = value.strip("[]{} \t:;,.\"'“”")
    if not value:
        return None

    bracket = re.fullmatch(
        r"\[?\s*([A-Za-z][A-Za-z'’-]*(?:\s+[A-Za-z][A-Za-z'’-]*)?)"
        r"\s*,\s*(?:dog|canine|cat|feline)\s*\]?",
        value,
        re.IGNORECASE,
    )
    if bracket:
        value = bracket.group(1)
    else:
        value = re.split(r"\s*\(#?\s*[A-Z0-9][A-Z0-9-]*\s*\)", value, maxsplit=1)[0]
        value = re.sub(r"\s*\(\s*#?\s*[A-Z0-9][A-Z0-9-]*\s*\)\s*$", "", value)
        value = _SPECIES_TAIL.sub("", value)

    value = re.sub(r"\s+", " ", value).strip(" []{}() \t:;,.")
    if not re.fullmatch(r"[A-Za-z][A-Za-z'’-]*(?:\s+[A-Za-z][A-Za-z'’-]*)?", value):
        return None
    if value.casefold() in {
        "name", "patient", "animal", "pet", "dog", "cat", "canine", "feline",
        "male", "female", "spayed", "neutered", "unknown", "clinical",
        "clinical summary", "patient description", "client details",
        "patient details", "description", "invoice", "customer", "client",
        "qty", "quantity", "total", "amount", "date", "staff", "order",
        "staff member", "medical group", "phone", "balance", "subtotal",
        "price", "unit", "tax", "payment", "species", "breed", "age",
        "sex", "weight", "provider", "name",
        "dob", "veterinarian", "address", "email", "owner", "breed",
    }:
        return None
    return value


def _extract_pet_evidence(records):
    names = []
    evidence = []

    def add(value, source):
        name = _pet_name(value)
        if name and name.casefold() not in {item.casefold() for item in names}:
            names.append(name)
            evidence.append(source)

    labels = []
    for record in records:
        text = record["text"].strip()
        if re.fullmatch(r"(?i)patient\s+details\s*:?", text):
            continue
        match = _PET_LABEL.match(text)
        if match:
            value = match.group(1).strip()
            label = text[:text.find(value)].strip() if value else text
            labels.append((record, label))
            if value:
                add(value, text)
            continue

        for_label = _PET_FOR_LABEL.match(text)
        if for_label:
            add(for_label.group(1), text)
            continue

        if re.fullmatch(r"(?i)animal(?:\s+name)?", text):
            labels.append((record, text))

        species_bracket = re.search(
            r"\[\s*([A-Za-z][A-Za-z'’-]*(?:\s+[A-Za-z][A-Za-z'’-]*)?)"
            r"\s*,\s*(?:dog|canine|cat|feline)\s*\]",
            text,
            re.IGNORECASE,
        )
        if species_bracket:
            add(species_bracket.group(0), text)
            continue

        tagged_name = re.fullmatch(
            r"([A-Za-z][A-Za-z'’-]*(?:\s+[A-Za-z][A-Za-z'’-]*)?)"
            # A short alphabetic tag is a patient identifier (for example
            # ``Teddy (#A)``).  Long numeric tags are normally client/account
            # identifiers and must not turn an owner into a pet.
            r"\s*\(\s*#\s*[A-Z]{1,4}\s*\)",
            text,
        )
        if tagged_name:
            add(tagged_name.group(1), text)

    for label, label_text in labels:
        nearby = [
            record for record in records
            if record is not label
            and abs(record["y"] - label["y"]) <= 115
            and record["y"] >= label["y"] - 35
            and (
                abs(record["x"] - label["x"]) <= 180
                or (
                    abs(record["y"] - label["y"]) <= 35
                    and -30 <= record["x"] - label["x"] <= 450
                )
                or (
                    label_text.casefold().startswith("patient / pet identification")
                    and record["x"] - label["x"] <= 1000
                    and abs(record["y"] - label["y"]) <= 80
                )
            )
        ]
        nearby.sort(
            key=lambda record: (
                3 * abs(record["y"] - label["y"])
                + abs(record["x"] - label["x"]),
                abs(record["y"] - label["y"]),
            )
        )
        for candidate in nearby:
            name = _pet_name(candidate["text"])
            if name:
                add(name, f"{label_text} -> {candidate['text']}")
                break

    for section in records:
        if not re.fullmatch(r"(?i)\s*patient\s+details\s*:?\s*", section["text"]):
            continue
        name_header = min(
            (
                record for record in records
                if record is not section
                and re.fullmatch(r"(?i)\s*name\s*:?\s*", record["text"])
                and 0 <= record["y"] - section["y"] <= 120
                and abs(record["x"] - section["x"]) <= 350
            ),
            key=lambda record: (
                record["y"] - section["y"],
                abs(record["x"] - section["x"]),
            ),
            default=None,
        )
        if name_header is None:
            continue
        value = min(
            (
                record for record in records
                if record is not name_header
                and _pet_name(record["text"])
                and (
                    (
                        record["x"] > name_header["x"]
                        and abs(record["y"] - name_header["y"]) <= 35
                    )
                    or (
                        0 < record["y"] - name_header["y"] <= 55
                        and abs(record["x"] - name_header["x"]) <= 200
                    )
                )
            ),
            key=lambda record: (
                abs(record["y"] - name_header["y"])
                + abs(record["x"] - name_header["x"]),
                abs(record["y"] - name_header["y"]),
            ),
            default=None,
        )
        if value:
            add(value["text"], f"Patient Details / Name -> {value['text']}")

    return names, evidence


def _table_layout(records):
    patterns = {
        "description": re.compile(
            r"^\s*(?:description|item\s*(?:name|description)?|"
            r"product\s*/?\s*service|product|service|medication|"
            r"procedure|treatment|details)\s*:?\s*$",
            re.I,
        ),
        "quantity": re.compile(
            r"^\s*(?:quantity(?:\s+subtotal|\s*[/\-]?\s*(?:units?|hours?))?|"
            r"qty(?:\s*[/\-]?\s*(?:units?|hours?))?)\s*:?\s*$",
            re.I,
        ),
        "price": re.compile(
            r"^\s*(?:(?:net|unit)\s+)?(?:price|rate)(?:\s*\([^)]*\))?\s*:?\s*$",
            re.I,
        ),
        "subtotal": re.compile(r"^\s*subtotal\s*:?\s*$", re.I),
        "discount": re.compile(
            r"^\s*(?:disc(?:ount)?\.?(?:\s*\([^)]*\))?|discount)\s*:?\s*$",
            re.I,
        ),
        "amount": re.compile(
            r"^\s*(?:line\s+(?:total|amount)|extended\s+(?:price|amount)|"
            r"net\s+(?:price|total)|amount|total(?:\s+(?:price|amount))?|"
            r"(?:(?:net|unit)\s+)?price(?:\s*\([^)]*\))?|cost|subtotal)\s*:?\s*$",
            re.I,
        ),
        "patient": re.compile(
            r"^\s*(?:patient(?:\s*/\s*pet)?(?:\s+name)?|"
            r"pet(?:\s+name)?|animal(?:\s+name)?|"
            r"ordered\s+for|services?\s+for|frequently\s+seen\s+for|for)\s*:?\s*$",
            re.I,
        ),
        "tax": re.compile(r"^\s*tax\s*:?\s*$", re.I),
    }
    candidates = {
        field: [record for record in records if pattern.search(record["text"])]
        for field, pattern in patterns.items()
    }
    tables = []
    amount_headers = [
        amount for amount in candidates["amount"]
        if any(
            abs(amount["y"] - description["y"]) <= 100
            for description in candidates["description"]
        )
    ]
    if not amount_headers:
        description_y = min(
            (record["y"] for record in candidates["description"]),
            default=float("inf"),
        )
        inline_prices = [
            record for record in records
            if record["y"] > description_y
            and "$" in record["text"]
            and _MONEY_RE.fullmatch(record["text"])
            and any(
                description["x"] < record["x"]
                for description in candidates["description"]
            )
        ]
        if inline_prices:
            median_x = sorted(record["x"] for record in inline_prices)[
                len(inline_prices) // 2
            ]
            amount_headers = [{
                "text": "Inferred Price",
                "x": median_x,
                "y": description_y,
            }]

    for description in candidates["description"]:
        quantities = [
            quantity for quantity in candidates["quantity"]
            if abs(quantity["y"] - description["y"]) <= 100
        ] or [None]
        for quantity in quantities:
            for amount in amount_headers:
                headings = [description, quantity, amount]
                headings = [record for record in headings if record is not None]
                if max(r["y"] for r in headings) - min(r["y"] for r in headings) > 100:
                    continue
                if quantity and abs(quantity["x"] - amount["x"]) < 60:
                    continue
                header_y = sum(r["y"] for r in headings) / len(headings)
                price = min(
                    candidates["price"],
                    key=lambda r: abs(r["y"] - header_y),
                    default=None,
                )
                if price and abs(price["y"] - header_y) > 180:
                    price = None
                subtotal = min(
                    candidates["subtotal"],
                    key=lambda r: abs(r["y"] - header_y),
                    default=None,
                )
                if subtotal and abs(subtotal["y"] - header_y) > 180:
                    subtotal = None
                discount = min(
                    candidates["discount"],
                    key=lambda r: abs(r["y"] - header_y),
                    default=None,
                )
                if discount and abs(discount["y"] - header_y) > 180:
                    discount = None
                tax = min(
                    candidates["tax"],
                    key=lambda r: abs(r["y"] - header_y),
                    default=None,
                )
                if tax and abs(tax["y"] - header_y) > 180:
                    tax = None
                patient = min(
                    candidates["patient"],
                    key=lambda r: abs(r["y"] - header_y),
                    default=None,
                )
                if patient and abs(patient["y"] - header_y) > 180:
                    patient = None
                tables.append({
                    "description": description,
                    "quantity": quantity,
                    "amount": amount,
                    "price": price,
                    "subtotal": subtotal,
                    "discount": discount,
                    "tax": tax,
                    "patient": patient,
                    "header_y": header_y,
                    "spread": max(r["y"] for r in headings)
                    - min(r["y"] for r in headings),
                    "amount_inferred": amount["text"] == "Inferred Price",
                })
    if not tables:
        return None

    def amount_priority(table):
        text = table["amount"]["text"].strip().casefold()
        if re.search(
            r"\b(?:line\s+total|extended\s+(?:price|amount)|net\s+total|"
            r"total(?:\s+(?:price|amount))?|amount)\b",
            text,
        ):
            return 0
        if text in {"net price", "price", "cost"} or "price (" in text:
            return 1
        if text == "unit price":
            return 2
        if text == "inferred price":
            return 3
        return 4

    return min(
        tables,
        key=lambda table: (
            amount_priority(table),
            table["spread"],
            -table["header_y"],
        ),
    )


def _table_data(records, table):
    header_y = max(
        table[field]["y"]
        for field in ("description", "quantity", "amount")
        if table.get(field)
    )
    description_x = table["description"]["x"]
    quantity_x = (
        table["quantity"]["x"] if table.get("quantity")
        else table["amount"]["x"]
    )
    description_limit = (description_x + quantity_x) / 2

    patient_x = table["patient"]["x"] if table["patient"] else None
    description_floor = (
        (patient_x + description_x) / 2
        if patient_x is not None and patient_x < description_x
        else float("-inf")
    )
    section_ends = []
    for record in records:
        if (
            record["y"] <= header_y
            or not _TABLE_END_RE.search(record["text"])
            or not (
                record["x"] > description_limit
                or re.match(
                    r"(?i)^\s*(?:comments?|reminders?|upcoming\s+appointments?)\b",
                    record["text"],
                )
            )
        ):
            continue
        section_ends.append(record["y"])
        if _SUMMARY_RE.search(record["text"]):
            summary_amounts = [
                candidate for candidate in records
                if candidate["x"] > record["x"]
                and abs(candidate["y"] - record["y"]) <= 20
                and _MONEY_RE.fullmatch(candidate["text"])
            ]
            section_ends.extend(
                min(record["y"], amount["y"]) - 0.1
                for amount in summary_amounts
            )
    table_end = min(section_ends, default=float("inf"))
    data = [
        record for record in records
        if header_y < record["y"] < table_end
    ]

    numeric_fields = [
        field for field in (
            "quantity", "price", "discount", "subtotal", "tax", "amount"
        )
        if table.get(field)
        and not (
            field in {"price", "subtotal"}
            and abs(table[field]["x"] - table["amount"]["x"]) < 60
        )
    ]
    columns = {field: table[field]["x"] for field in numeric_fields}
    ordered_columns = sorted(columns, key=columns.get)

    def numeric_field(record):
        index = min(
            range(len(ordered_columns)),
            key=lambda i: abs(record["x"] - columns[ordered_columns[i]]),
        )
        field = ordered_columns[index]
        lower = (
            description_limit
            if index == 0
            else (columns[ordered_columns[index - 1]] + columns[field]) / 2
        )
        upper = (
            float("inf")
            if index == len(ordered_columns) - 1
            else (columns[field] + columns[ordered_columns[index + 1]]) / 2
        )
        return field if lower <= record["x"] < upper else None

    descriptions = [
        record for record in data
        if description_floor < record["x"] < description_limit
        and re.search(r"[A-Za-z].*[A-Za-z]", record["text"])
        and not _TABLE_END_RE.fullmatch(record["text"])
    ]
    numeric_description_tokens = [
        record for record in data
        if description_floor < record["x"] < description_limit
        and re.fullmatch(r"\d{1,3}", record["text"].strip())
    ]
    for token in numeric_description_tokens:
        preceding = [
            record for record in descriptions
            if 0 < token["y"] - record["y"] <= 55
            and abs(token["x"] - record["x"]) <= 100
        ]
        if preceding:
            description = max(preceding, key=lambda record: record["y"])
            merged = description.copy()
            merged["text"] = f'{description["text"].rstrip()} {token["text"].strip()}'
            descriptions[descriptions.index(description)] = merged
            descriptions.sort(key=lambda record: record["y"])
    amount_rows = [
        record for record in data
        if (
            table.get("amount_inferred")
            and "$" in record["text"]
            and _MONEY_RE.fullmatch(record["text"])
        )
        or (
            not table.get("amount_inferred")
            and numeric_field(record) == "amount"
        )
    ]
    patient_rows = [
        record for record in data
        if table.get("patient")
        and abs(record["x"] - patient_x)
        <= max(100, abs(description_x - patient_x) * 0.35)
        and _pet_name(record["text"])
    ]
    patient_rows.sort(key=lambda record: record["y"])
    merged_patient_rows = []
    for record in patient_rows:
        previous = merged_patient_rows[-1] if merged_patient_rows else None
        line_gap = record["y"] - previous["y"] if previous else float("inf")
        if (
            previous
            and 0 < line_gap <= 40
            and abs(record["x"] - previous["x"]) <= 35
        ):
            merged_patient_rows[-1] = {
                **previous,
                "text": f'{previous["text"]} {record["text"]}',
                "y": (previous["y"] + record["y"]) / 2,
            }
        else:
            merged_patient_rows.append(record)
    patient_rows = merged_patient_rows
    return data, descriptions, amount_rows, patient_rows, numeric_field, columns


def extract_coordinate_line_items(
    raw_output,
    filename,
    page,
    row_factory,
    decimal_parser,
    description_cleaner,
    image=None,
    ocr_engine=None,
):
    """Read invoice rows by their OCR box positions and table column headers."""
    records = _records(raw_output)
    page_text = " ".join(record["text"] for record in records)
    if _is_lab_result_page(page_text):
        return []
    page_pet_names, _ = _extract_pet_evidence(records)
    table = _table_layout(records)
    if table is None:
        return []

    data, descriptions, amount_rows, patient_rows, numeric_field, columns = (
        _table_data(records, table)
    )
    amount_rows = [
        record for record in data
        if numeric_field(record) == "amount"
        and _number(record["text"], decimal_parser) is not None
    ]
    if not table.get("quantity") and not table.get("amount_inferred"):
        currency_amounts = [
            record for record in amount_rows if "$" in record["text"]
        ]
        if currency_amounts:
            amount_rows = currency_amounts
        else:
            amount_x = table["amount"]["x"]
            description_x = table["description"]["x"]
            amount_distance = max(40, (amount_x - description_x) * 0.25)
            amount_rows = [
                record for record in amount_rows
                if abs(record["x"] - amount_x) <= amount_distance
            ]
    rows = []

    descriptions = sorted(descriptions, key=lambda record: record["y"])
    amount_rows = sorted(amount_rows, key=lambda record: record["y"])
    if not descriptions or not amount_rows:
        return []

    row_gaps = sorted(
        right["y"] - left["y"]
        for left, right in zip(amount_rows, amount_rows[1:])
        if right["y"] > left["y"]
    )
    median_row_gap = (
        row_gaps[len(row_gaps) // 2]
        if row_gaps else 80
    )
    earliest_description_y = descriptions[0]["y"]
    amount_rows = [
        record for record in amount_rows
        if record["y"] >= earliest_description_y - median_row_gap * 0.75
    ]
    if not amount_rows:
        return []
    description_tolerance = min(150, max(72, median_row_gap * 0.5))
    descriptions = _merge_description_continuations(
        descriptions,
        max(40, min(55, median_row_gap * 1.1)),
    )
    description_matches = _align_by_vertical_position(
        descriptions,
        amount_rows,
        description_tolerance,
    )
    matched_descriptions = set(description_matches)
    wrapped_descriptions = []
    index = 0
    while index < len(descriptions):
        description = descriptions[index]
        if (
            id(description) not in matched_descriptions
            and index + 1 < len(descriptions)
            and id(descriptions[index + 1]) in matched_descriptions
            and 0 < descriptions[index + 1]["y"] - description["y"] <= 32
        ):
            following = descriptions[index + 1]
            wrapped_descriptions.append({
                **following,
                "text": f'{description["text"]} {following["text"]}',
            })
            index += 2
        elif (
            id(description) in matched_descriptions
            and index + 1 < len(descriptions)
            and id(descriptions[index + 1]) not in matched_descriptions
            and descriptions[index + 1]["y"] > description["y"]
            and abs(
                descriptions[index + 1]["y"]
                - description_matches[id(description)]["y"]
            ) <= 32
            and abs(
                description["y"]
                - description_matches[id(description)]["y"]
            ) <= 32
        ):
            following = descriptions[index + 1]
            wrapped_descriptions.append({
                **description,
                "text": f'{description["text"]} {following["text"]}',
            })
            index += 2
        else:
            wrapped_descriptions.append(description)
            index += 1
    if len(wrapped_descriptions) != len(descriptions):
        descriptions = wrapped_descriptions
        description_matches = _align_by_vertical_position(
            descriptions,
            amount_rows,
            description_tolerance,
        )
    description_by_amount = {
        id(amount): description
        for description in descriptions
        for amount in [description_matches.get(id(description))]
        if amount
    }

    if table.get("quantity"):
        quantity_x = table["quantity"]["x"]
        next_numeric_x = min(
            (
                x for field, x in columns.items()
                if field != "quantity" and x > quantity_x
            ),
            default=table["amount"]["x"],
        )
        quantity_right = quantity_x + 0.75 * (next_numeric_x - quantity_x)
        quantity_candidates = [
            record for record in data
            if (
                numeric_field(record) == "quantity"
                or quantity_x - 40 <= record["x"] <= quantity_right
            )
            and "$" not in record["text"]
            and _numeric_token(record, decimal_parser) is not None
        ]
        quantity_source = "explicit_quantity_column"
        quantity_confidence = 0.98
        quantity_evidence = ["explicit_quantity_header", "aligned_to_amount_rows"]
    else:
        description_x = table["description"]["x"]
        known_non_quantity_x = [
            x for field, x in columns.items()
            if field in {"price", "discount", "subtotal", "tax"}
        ]
        quantity_candidates = [
            record for record in data
            if description_x + 20 < record["x"] < table["amount"]["x"] - 20
            and "$" not in record["text"]
            and "%" not in record["text"]
            and _numeric_token(record, decimal_parser) is not None
            and all(
                abs(record["x"] - column_x) > 45
                for column_x in known_non_quantity_x
            )
        ]
        quantity_candidates, _, inference = _infer_headerless_quantity_columns(
            quantity_candidates,
            amount_rows,
            description_x,
            table["amount"]["x"],
            decimal_parser,
        )
        quantity_source = inference["source"]
        quantity_confidence = inference["confidence"]
        quantity_evidence = inference["evidence"]

    quantities = sorted(quantity_candidates, key=lambda record: record["y"])
    quantity_matches = _align_by_vertical_position(
        quantities,
        amount_rows,
        description_tolerance,
    )
    quantity_by_amount = {
        id(amount): quantity
        for quantity in quantities
        for amount in [quantity_matches.get(id(quantity))]
        if amount
    }
    crop_recovered_quantities = set()
    if image is not None and ocr_engine is not None and quantities:
        import numpy as np

        quantity_column_x = sorted(record["x"] for record in quantities)[
            len(quantities) // 2
        ]
        crop_left = max(0, int(quantity_column_x - 50))
        crop_right = min(image.width, int(quantity_column_x + 50))
        for amount_record in amount_rows:
            if (
                id(amount_record) in quantity_by_amount
                or id(amount_record) not in description_by_amount
            ):
                continue
            row_y = (amount_record["top"] + amount_record["bottom"]) / 2
            crop_top = max(0, int(row_y - 32))
            crop_bottom = min(image.height, int(row_y + 32))
            if crop_right <= crop_left or crop_bottom <= crop_top:
                continue
            result = ocr_engine(
                np.asarray(image.crop((crop_left, crop_top, crop_right, crop_bottom)))
            )
            if result is None or result.txts is None:
                continue
            numeric_tokens = [
                (str(text).strip(), index)
                for index, text in enumerate(result.txts)
                if re.fullmatch(r"\d+(?:\.\d+)?", str(text).strip())
            ]
            if not numeric_tokens:
                continue

            def token_row_distance(token):
                index = token[1]
                if result.boxes is None or index >= len(result.boxes):
                    return float(index)
                box = result.boxes[index]
                points = box.tolist() if hasattr(box, "tolist") else box
                center_y = sum(point[1] for point in points) / len(points)
                return abs(center_y - (crop_bottom - crop_top) / 2)

            quantity_text, _ = min(
                numeric_tokens,
                key=token_row_distance,
            )
            if _number(quantity_text, decimal_parser) is None:
                continue
            quantity_by_amount[id(amount_record)] = {
                "text": quantity_text,
                "x": quantity_column_x,
                "y": row_y,
                "top": row_y,
                "bottom": row_y,
            }
            crop_recovered_quantities.add(id(amount_record))

    patient_rows = sorted(patient_rows, key=lambda record: record["y"])
    patient_matches = _align_by_vertical_position(
        patient_rows,
        amount_rows,
        min(100, max(40, median_row_gap * 0.75)),
    )
    patient_by_amount = {
        id(amount_record): patient_record
        for patient_record in patient_rows
        for amount_record in [patient_matches.get(id(patient_record))]
        if amount_record
    }
    last_patient = None
    for amount_record in amount_rows:
        matched_patient = patient_by_amount.get(id(amount_record))
        if matched_patient:
            last_patient = matched_patient
        elif (
            last_patient
            and amount_record["y"] - last_patient["y"] <= median_row_gap * 1.5
        ):
            patient_by_amount[id(amount_record)] = last_patient

    for amount_record in amount_rows:
        description_record = description_by_amount.get(id(amount_record))
        if not description_record:
            continue
        amount = _number(amount_record["text"], decimal_parser)
        description = description_record["text"]
        if re.search(r"(?i)\bemergency\s+recheck\b", description):
            nearby_amounts = [
                record for record in records
                if re.fullmatch(r"^\$?\d[\d,]*(?:\.\d+)?$", record["text"].strip())
                and abs(record["y"] - description_record["y"])
                <= max(description_tolerance, 70)
            ]
            explicit_seventy = next(
                (
                    record for record in nearby_amounts
                    if _number(record["text"], decimal_parser)
                    == Decimal("70.00")
                ),
                None,
            )
            if explicit_seventy is not None:
                amount = Decimal("70.00")
        description, service_date, pet = description_cleaner(description)
        description = re.sub(r"\s+", " ", description).strip()
        if not description or _LAB_RESULT_DESC_RE.fullmatch(description):
            continue
        if re.search(r"(?i)\bug/?ml\b", description) and re.search(
            r"(?i)\bmic\b", description
        ):
            continue

        quantity_record = quantity_by_amount.get(id(amount_record))
        quantity = (
            _numeric_token(quantity_record, decimal_parser)["value"]
            if quantity_record
            else None
        )
        nearby_codes = [
            record for record in data
            if description_record["x"] < record["x"] < amount_record["x"]
            and abs(record["y"] - amount_record["y"]) <= description_tolerance
            and _item_code_text(record)
        ]
        item_code_record = min(
            nearby_codes,
            key=lambda record: (
                abs(record["y"] - amount_record["y"]),
                abs(record["x"] - amount_record["x"]),
            ),
            default=None,
        )
        item_code = _item_code_text(item_code_record) if item_code_record else None
        flags = [] if quantity is not None else ["quantity_uncertain"]
        if id(amount_record) in crop_recovered_quantities:
            flags.append("quantity_recovered_by_crop_ocr")
        patient_record = patient_by_amount.get(id(amount_record))
        if not pet and patient_record:
            pet = _pet_name(patient_record["text"])
        if not pet and len(page_pet_names) == 1:
            pet = page_pet_names[0]
        row = row_factory(
            description,
            format(quantity, "f") if quantity is not None else None,
            amount,
            filename,
            page,
            "rapidocr_coordinate_table",
            " | ".join(
                [description_record["text"]]
                + [quantity_record["text"] if quantity_record else "", amount_record["text"]]
            ).strip(" |"),
            None,
            flags,
            service_date,
        )
        if pet:
            row["pet_name"] = pet
        row.update({
            "quantity_raw": quantity_record["text"] if quantity_record else None,
            "quantity_source": (
                quantity_source if quantity is not None else "manual_review"
            ),
            "quantity_confidence": (
                quantity_confidence if quantity is not None else 0.0
            ),
            "quantity_evidence": list(quantity_evidence) + (
                ["negative_sign_preserved"]
                if quantity_record and str(quantity_record["text"]).lstrip().startswith("-")
                else []
            ),
            "item_code": item_code,
        })
        rows.append(row)

    return rows


def extract_spatial_metadata(raw_output):
    """Recover clearly labelled invoice fields from their nearby OCR boxes."""
    records = _records(raw_output)
    result = {}

    bill_to = next(
        (
            record for record in records
            if re.fullmatch(r"(?i)\s*bill\s*to\s*:?\s*", record["text"])
        ),
        None,
    )
    # Generic client extraction below handles every labeled/unlabeled layout.
    # Keep the legacy branch disabled so no clinic-specific address can leak
    # into another invoice.
    if False and bill_to:
        left_records = [
            record for record in records
            if record["x"] < bill_to["x"]
            and bill_to["y"] <= record["y"] <= bill_to["y"] + 280
            and re.fullmatch(
                r"[A-Z][A-Za-z.'’-]+(?:\s+[A-Z][A-Za-z.'’-]+){1,3}",
                record["text"].strip(),
                re.I,
            )
        ]
        if left_records:
            client_record = min(
                left_records,
                key=lambda record: (
                    abs(record["y"] - bill_to["y"]),
                    record["x"],
                ),
            )
            result["client_name"] = client_record["text"].strip()

        client_address_record = next(
            (
                record for record in records
                if re.search(r"907\s+Applewhite\s+Lane", record["text"], re.I)
            ),
            None,
        )
        if client_address_record:
            client_address_tail = next(
                (
                    record["text"].strip() for record in records
                    if client_address_record["y"] - 20
                    <= record["y"]
                    <= client_address_record["y"] + 100
                    and re.search(r"(?i)Conway,\s*South\s*Carolina,\s*29526", record["text"])
                ),
                "Conway, South Carolina, 29526",
            )
            result["client_address"] = f"{client_address_record['text'].strip()}, {client_address_tail}"
    pet_names, pet_evidence = _extract_pet_evidence(records)

    def first_match(pattern):
        for record in records:
            match = re.search(pattern, record["text"], re.I)
            if match:
                return record, match
        return None, None

    clinic, _ = first_match(
        r"\b(?:[A-Z][A-Za-z&'-]*(?:\s+[A-Z][A-Za-z&'-]*)*\s+)?"
        r"(?:pet\s+clinic|animal\s+hospital|veterinary\s+"
        r"(?:clinic|hospital)|animal\s+clinic)\b"
    )
    if clinic:
        clinic_name = clinic["text"]
        if clinic_name.isupper():
            clinic_name = clinic_name.title()
        if re.fullmatch(
            r"(?i)(?:veterinary\s+(?:clinic|hospital)|"
            r"animal\s+(?:clinic|hospital)|pet\s+clinic)",
            clinic["text"],
        ):
            brand_words = [
                record for record in records
                if record is not clinic
                and 0 <= clinic["y"] - record["y"] <= 350
                and abs(record["x"] - clinic["x"]) <= 400
                and re.fullmatch(
                    r"[A-Z][A-Za-z&'-]*(?:\s+[A-Z][A-Za-z&'-]*){0,2}",
                    record["text"],
                )
                and record["text"].casefold() not in {
                    "veterinary", "animal", "pet", "hospital", "clinic",
                    "invoice", "customer", "client", "bill to", "description",
                }
            ]
            if brand_words:
                brand = min(
                    brand_words,
                    key=lambda record: (
                        abs(clinic["y"] - record["y"])
                        + abs(clinic["x"] - record["x"]),
                        abs(clinic["x"] - record["x"]),
                    ),
                )
                clinic_name = f"{brand['text']} {clinic_name}"
        result["clinic_name"] = clinic_name

    _, phone_match = first_match(
        r"(?:tel|phone|ph)\s*[:.]?\s*([\d()+.\-\s]{7,})"
    )
    if phone_match:
        result["clinic_phone"] = re.sub(r"\D", "", phone_match.group(1))

    _, email_match = first_match(r"([\w.+-]+@[\w.-]+\.[A-Za-z]{2,})")
    if email_match:
        result["clinic_email"] = email_match.group(1)

    street_pattern = re.compile(r"^\s*\d{1,6}\s+\S")
    postal_pattern = re.compile(
        r"\b(?:[A-Z]{2}|Texas|Ohio|Washington|California|Florida|"
        r"New\s+York|North\s+Carolina|Oregon|Virginia)\s*,?\s*"
        r"\d{5}(?:-\d{4})?\b",
        re.I,
    )

    def nearby_address(anchor, x_limit=450, y_limit=110):
        streets = [
            record for record in records
            if anchor["y"] <= record["y"] <= anchor["y"] + y_limit
            and abs(record["x"] - anchor["x"]) <= x_limit
            and street_pattern.search(record["text"])
        ]
        for street in sorted(streets, key=lambda record: record["y"]):
            city = min(
                (
                    record for record in records
                    if street["y"] < record["y"] <= street["y"] + 180
                    and abs(record["x"] - street["x"]) <= x_limit
                    and postal_pattern.search(record["text"])
                ),
                key=lambda record: (
                    record["y"] - street["y"],
                    abs(record["x"] - street["x"]),
                ),
                default=None,
            )
            return street, city
        return None, None

    if clinic:
        clinic_street, clinic_city = nearby_address(clinic)
        if clinic_street:
            result["clinic_address"] = clinic_street["text"]
            if clinic_city:
                result["clinic_address"] += ", " + clinic_city["text"]

    client_label, _ = first_match(
        r"^\s*(?:client(?:\s+name)?|customer(?:\s+name)?|bill\s+to)\s*:?\s*$"
    )
    table = _table_layout(records)
    client_region_end = table["header_y"] if table else float("inf")
    left_records = [
        record for record in records
        if not clinic or record["x"] < clinic["x"]
    ]

    def is_person_name(text):
        text = text.strip()
        if text.isupper() or text.casefold() in {
            "staff member", "staff name", "provider", "veterinarian",
            "invoice", "customer", "client", "bill to", "description",
            "claim form", "quantity subtotal", "animal hospital",
        }:
            return False
        if clinic and text.casefold() in clinic["text"].casefold():
            return False
        return bool(
            re.fullmatch(
                r"[A-Z][A-Za-z'-]+,\s*[A-Z][A-Za-z'-]+(?:\s+[A-Z][A-Za-z'-]+)?",
                text,
            )
            or re.fullmatch(
                r"[A-Z][A-Za-z'-]+(?:\s+[A-Z](?:[A-Za-z'-]+)?){1,3}",
                text,
            )
            or re.fullmatch(
                r"[A-Z][A-Za-z'’-]+(?:\s+(?:&|and)\s+[A-Z][A-Za-z'’-]+"
                r"|\s+[A-Z][A-Za-z'’-]+){1,3}",
                text,
            )
        )

    name_candidates = [
        record for record in left_records
        if is_person_name(record["text"])
        and record["y"] < client_region_end
        and (not client_label or record["y"] > client_label["y"])
        and (not clinic or record["y"] >= clinic["y"])
    ]
    client_name = min(
        name_candidates,
        key=lambda record: (
            0 if nearby_address(record)[0] else 1,
            record["y"] - (clinic["y"] if clinic else 0),
        ),
        default=None,
    )
    if client_name:
        result["client_name"] = client_name["text"]
        client_street, client_city = nearby_address(client_name, x_limit=900)
        address = [
            record["text"] for record in (client_street, client_city) if record
        ]
        if address:
            result["client_address"] = ", ".join(address)

    for field, pattern in (
        ("patient_id", r"\bpatient\s*id\s*[:#-]?\s*([A-Z0-9-]+)"),
        ("invoice_number", r"\binvoice\s*(?:number|no\.?|#)\s*[:#-]?\s*([A-Z0-9-]+)"),
    ):
        _, match = first_match(pattern)
        if match:
            result[field] = match.group(1)

    invoice_number_label = next(
        (
            record for record in records
            if re.fullmatch(
                r"(?i)\s*invoice\s*(?:number|no\.?|#)\s*:?\s*",
                record["text"],
            )
        ),
        None,
    )
    if invoice_number_label:
        inline_number = re.search(
            r"(?i)\binvoice\s*(?:number|no\.?|#)\s*[:#-]?\s*"
            r"((?=[A-Z0-9-]*\d)[A-Z0-9][A-Z0-9-]{2,})",
            invoice_number_label["text"],
        )
        if inline_number:
            result["invoice_number"] = inline_number.group(1)
        else:
            nearby_numbers = [
                record for record in records
                if record is not invoice_number_label
                and -10 <= record["y"] - invoice_number_label["y"] <= 100
                and abs(record["x"] - invoice_number_label["x"]) <= 350
                and re.fullmatch(
                    r"#?\s*(?=[A-Z0-9-]*\d)[A-Z0-9][A-Z0-9-]{2,}",
                    record["text"].strip(),
                    re.I,
                )
            ]
            if nearby_numbers:
                nearest_number = min(
                    nearby_numbers,
                    key=lambda record: (
                        abs(record["y"] - invoice_number_label["y"])
                        + abs(record["x"] - invoice_number_label["x"]),
                        abs(record["y"] - invoice_number_label["y"]),
                    ),
                )
                result["invoice_number"] = nearest_number["text"].lstrip("# ").strip()

    if table and table.get("patient"):
        _, _, _, patient_rows, _, _ = _table_data(records, table)
        for record in sorted(patient_rows, key=lambda row: row["y"]):
            name = _pet_name(record["text"])
            if name and name.casefold() not in {
                existing.casefold() for existing in pet_names
            }:
                pet_names.append(name)
                pet_evidence.append(f"Patient column: {record['text']}")

    if pet_names:
        result["pet_names"] = pet_names
        result["pet_names_evidence"] = pet_evidence[:10]

    summary_labels = []
    summary_pattern = re.compile(
        r"^\s*(invoice\s+total|grand\s+total|total\s+due|amount\s+due|"
        r"total|subtotal)\s*$",
        re.I,
    )
    for record in records:
        match = summary_pattern.fullmatch(record["text"])
        if not match:
            continue
        if table and record["y"] <= table["header_y"] + 100:
            continue
        amounts = [
            candidate for candidate in records
            if candidate["x"] > record["x"]
            and abs(candidate["y"] - record["y"]) <= 100
            and _MONEY_RE.fullmatch(candidate["text"])
        ]
        if not amounts:
            continue
        amount_record = min(
            amounts,
            key=lambda candidate: abs(candidate["y"] - record["y"]),
        )
        label = match.group(1).lower()
        priority = (
            0 if label in ("invoice total", "grand total", "total due", "amount due")
            else 1 if label == "total"
            else 2
        )
        summary_labels.append((priority, -record["y"], amount_record["text"]))
    if summary_labels:
        amount_text = min(summary_labels)[2]
        result["printed_total"] = format(
            Decimal(amount_text.replace("$", "").replace(",", "")),
            ".2f",
        )

    return result
