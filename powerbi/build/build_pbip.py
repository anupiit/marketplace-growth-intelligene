"""Generate the MGIP Power BI project (PBIP) from model_spec + report_spec and validate it.

    python powerbi/build/fetch_schemas.py      # once: official PBIR schemas for validation
    python powerbi/build/build_pbip.py         # writes powerbi/MGIP.pbip, MGIP.SemanticModel/, MGIP.Report/

Semantic model: model.bim (TMSL JSON), Import mode, PostgreSQL connector, server/database as M
parameters. NO credentials are written anywhere: Power BI asks for them at the first refresh and
keeps them in the user's local credential store. Report: PBIR folder format; every report JSON file
is validated against the official Microsoft schemas (powerbi/build/schemas), and the model is checked
structurally (columns, relationships, measure references). DAX is NOT evaluated here: open the project
in Power BI Desktop to compile and refresh it (see docs/POWERBI.md).
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import uuid
from pathlib import Path
from typing import Any

import report_spec as rs
from jsonschema import Draft7Validator
from model_spec import MODEL, Col, Measure, Table
from referencing import Registry, Resource

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NAME = "MGIP"
SM_DIR, RPT_DIR = ROOT / f"{NAME}.SemanticModel", ROOT / f"{NAME}.Report"
SCHEMAS = HERE / "schemas"
WEB = "https://developer.microsoft.com/json-schemas/"
S_PBIR = WEB + "fabric/item/report/definitionProperties/2.0.0/schema.json"
S_PBISM = WEB + "fabric/item/semanticModel/definitionProperties/1.0.0/schema.json"
S_VERSION = WEB + "fabric/item/report/definition/versionMetadata/1.0.0/schema.json"
S_REPORT = WEB + "fabric/item/report/definition/report/2.0.0/schema.json"
S_PAGES = WEB + "fabric/item/report/definition/pagesMetadata/1.0.0/schema.json"
S_PAGE = WEB + "fabric/item/report/definition/page/2.0.0/schema.json"
S_VISUAL = WEB + "fabric/item/report/definition/visualContainer/2.1.0/schema.json"
THEME_FILE = "MGIP_Theme.json"
PG_SERVER, PG_DATABASE = (
    "localhost:5433",
    "marketplace",
)  # not secrets; credentials are never stored
M_TYPES = {
    "int64": "Int64.Type",
    "double": "type number",
    "decimal": "Currency.Type",
    "string": "type text",
    "dateTime": "type date",
    "boolean": "type logical",
}
# Validated categorical palette (dataviz skill, light) + surface/ink tokens
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#6b6a65", "#e7e6e1"


def stable_id(*parts: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "mgip/" + "/".join(parts)))


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# ===================================================================================== model
def m_query(t: Table) -> str:
    steps = [
        "let",
        "    Source = PostgreSQL.Database(PgServer, PgDatabase),",
        f'    Data = Source{{[Schema = "mart", Item = "{t.mart_object}"]}}[Data],',
    ]
    prev = "Data"
    for i, step in enumerate(t.m_steps, 1):
        body = step.replace('#"prev"', prev)  # Python 3.11: no reused quotes inside f-strings
        steps.append(f"    Step{i} = {body},")
        prev = f"Step{i}"
    sources = ", ".join(f'"{c.source}"' for c in t.columns)
    types = ", ".join(f'{{"{c.source}", {M_TYPES[c.dtype]}}}' for c in t.columns)
    steps += [
        f"    Selected = Table.SelectColumns({prev}, {{{sources}}}),",
        f"    Typed = Table.TransformColumnTypes(Selected, {{{types}}})",
        "in",
        "    Typed",
    ]
    return "\n".join(steps)


def column_json(c: Col) -> dict[str, Any]:
    out: dict[str, Any] = {
        "name": c.name,
        "dataType": c.dtype,
        "sourceColumn": c.source,
        "summarizeBy": "none",
        "lineageTag": stable_id("col", c.name, c.source),
    }
    if c.fmt:
        out["formatString"] = c.fmt
    if c.hidden:
        out["isHidden"] = True
    if c.key:
        out["isKey"] = True
    if c.sort_by:
        out["sortByColumn"] = c.sort_by
    if c.description:
        out["description"] = c.description
    return out


def measure_json(ms: Measure) -> dict[str, Any]:
    out: dict[str, Any] = {
        "name": ms.name,
        "expression": ms.expression,
        "displayFolder": ms.folder,
        "description": ms.description,
        "lineageTag": stable_id("measure", ms.name),
    }
    if ms.fmt:
        out["formatString"] = ms.fmt
    return out


def build_model() -> dict[str, Any]:
    tables: list[dict[str, Any]] = []
    for t in MODEL.tables:
        tj: dict[str, Any] = {
            "name": t.name,
            "description": t.description,
            "lineageTag": stable_id("table", t.name),
            "columns": [column_json(c) for c in t.columns],
            "partitions": [
                {
                    "name": t.name,
                    "mode": "import",
                    "source": {"type": "m", "expression": m_query(t).split("\n")},
                }
            ],
        }
        if t.is_date_table:
            tj["dataCategory"] = "Time"
        tables.append(tj)
    tables.append(
        {
            "name": rs.MEASURES_TABLE,
            "description": "All report measures (explicit measures only).",
            "lineageTag": stable_id("table", rs.MEASURES_TABLE),
            "columns": [
                {
                    "name": "_",
                    "dataType": "string",
                    "isHidden": True,
                    "type": "calculatedTableColumn",
                    "sourceColumn": "[_]",
                    "summarizeBy": "none",
                    "lineageTag": stable_id("col", "_measures"),
                }
            ],
            "partitions": [
                {
                    "name": rs.MEASURES_TABLE,
                    "mode": "import",
                    "source": {"type": "calculated", "expression": 'ROW("_", BLANK())'},
                }
            ],
            "measures": [measure_json(x) for x in MODEL.measures],
        }
    )
    rels = []
    for r in MODEL.relationships:
        rj: dict[str, Any] = {
            "name": stable_id("rel", r.from_table, r.from_column, r.to_table, r.to_column),
            "fromTable": r.from_table,
            "fromColumn": r.from_column,
            "toTable": r.to_table,
            "toColumn": r.to_column,
        }
        if not r.active:
            rj["isActive"] = False
        rels.append(rj)
    param = '"{v}" meta [IsParameterQuery = true, Type = "Text", IsParameterQueryRequired = true]'
    return {
        "name": NAME,
        "compatibilityLevel": 1567,
        "model": {
            "culture": "en-US",
            "description": "MGIP marketplace analytics (SYNTHETIC data). Source: PostgreSQL mart schema via the "
            "read-only mgip_bi role. No credentials are stored in this file.",
            "discourageImplicitMeasures": True,
            "defaultPowerBIDataSourceVersion": "powerBI_V3",
            "sourceQueryCulture": "en-US",
            "dataAccessOptions": {"legacyRedirects": True, "returnErrorValuesAsNull": True},
            "tables": tables,
            "relationships": rels,
            "expressions": [
                {
                    "name": "PgServer",
                    "kind": "m",
                    "expression": param.format(v=PG_SERVER),
                    "description": "PostgreSQL host:port (the Docker container publishes 5433)",
                },
                {
                    "name": "PgDatabase",
                    "kind": "m",
                    "expression": param.format(v=PG_DATABASE),
                    "description": "Database holding the approved mart schema",
                },
            ],
            "annotations": [{"name": "PBI_ProTooling", "value": '["DevMode"]'}],
        },
    }


def check_model(model: dict[str, Any]) -> list[str]:
    """Structural checks the PBIP format can't express: names, keys, relationships, DAX references."""
    problems: list[str] = []
    tables = {t["name"]: t for t in model["model"]["tables"]}
    cols = {t: {c["name"] for c in tables[t]["columns"]} for t in tables}
    measures = {x["name"] for x in tables[rs.MEASURES_TABLE]["measures"]}
    for t, tj in tables.items():
        names = [c["name"] for c in tj["columns"]]
        if len(names) != len(set(names)):
            problems.append(f"{t}: duplicate column names")
        for c in tj["columns"]:
            if c.get("sortByColumn") and c["sortByColumn"] not in cols[t]:
                problems.append(f"{t}[{c['name']}] sorts by missing column {c['sortByColumn']}")
    for r in model["model"]["relationships"]:
        for side in ("from", "to"):
            if r[f"{side}Column"] not in cols.get(r[f"{side}Table"], set()):
                problems.append(
                    f"relationship {side} {r[f'{side}Table']}[{r[f'{side}Column']}] missing"
                )
    pairs = [
        (r["fromTable"], r["toTable"])
        for r in model["model"]["relationships"]
        if r.get("isActive", True)
    ]
    if len(pairs) != len(set(pairs)):
        problems.append("two ACTIVE relationships between the same tables (ambiguous)")
    ref_col = re.compile(r"'([^']+)'\[([^\]]+)\]")
    ref_measure = re.compile(r"(?<![\]'\w])\[([^\]]+)\]")
    for x in tables[rs.MEASURES_TABLE]["measures"]:
        expr = x["expression"]
        for t, c in ref_col.findall(expr):
            if t not in tables:
                problems.append(f"measure [{x['name']}]: unknown table '{t}'")
            elif c not in cols[t]:
                problems.append(f"measure [{x['name']}]: unknown column '{t}'[{c}]")
        stripped = ref_col.sub("", re.sub(r'"[^"]*"', '""', expr))
        for name in ref_measure.findall(stripped):
            if name not in measures:
                problems.append(f"measure [{x['name']}]: unknown measure [{name}]")
    if len(measures) != len(tables[rs.MEASURES_TABLE]["measures"]):
        problems.append("duplicate measure names")
    return problems


# ===================================================================================== report
def lit(value: Any) -> dict[str, Any]:
    if isinstance(value, bool):
        v = "true" if value else "false"
    elif isinstance(value, int):
        v = f"{value}L"
    elif isinstance(value, float):
        v = f"{value}D"
    else:
        v = "'" + str(value).replace("'", "''") + "'"
    return {"expr": {"Literal": {"Value": v}}}


def color(hex_: str) -> dict[str, Any]:
    return {"solid": {"color": lit(hex_)}}


def projection(f: rs.F) -> dict[str, Any]:
    return {"field": f.expr(), "queryRef": f.query_ref, "nativeQueryRef": f.prop}


def container_objects(v: rs.Visual) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if v.title is not None:
        out["title"] = [
            {
                "properties": {
                    "show": lit(True),
                    "text": lit(v.title),
                    "fontColor": color(INK),
                    "fontSize": lit(11.0),
                    "bold": lit(True),
                }
            }
        ]
    if v.subtitle is not None:
        text = {"expr": v.subtitle.expr()} if isinstance(v.subtitle, rs.F) else lit(v.subtitle)
        out["subTitle"] = [
            {
                "properties": {
                    "show": lit(True),
                    "text": text,
                    "fontColor": color(INK2),
                    "fontSize": lit(8.0),
                }
            }
        ]
    if v.vtype not in ("textbox", "actionButton"):
        out["background"] = [
            {"properties": {"show": lit(True), "color": color("#ffffff"), "transparency": lit(0.0)}}
        ]
        out["border"] = [
            {"properties": {"show": lit(True), "color": color(GRID), "radius": lit(6.0)}}
        ]
        out["dropShadow"] = [{"properties": {"show": lit(False)}}]
    return out


def textbox_objects(lines: list[tuple[str, int, bool, str]]) -> dict[str, Any]:
    paragraphs = [
        {
            "textRuns": [
                {
                    "value": text,
                    "textStyle": {
                        "fontSize": f"{size}pt",
                        "color": col_,
                        **({"fontWeight": "bold"} if bold else {}),
                    },
                }
            ]
        }
        for text, size, bold, col_ in lines
    ]
    return {"general": [{"properties": {"paragraphs": paragraphs}}]}


def visual_json(v: rs.Visual, z: int) -> dict[str, Any]:
    body: dict[str, Any] = {"visualType": v.vtype}
    objects: dict[str, Any] = {}
    roles = {k: fs for k, fs in v.roles.items() if fs}
    if roles:
        query: dict[str, Any] = {
            "queryState": {
                r: {"projections": [projection(f) for f in fs]} for r, fs in roles.items()
            }
        }
        if v.sort is not None:
            f, direction = v.sort
            query["sortDefinition"] = {
                "sort": [{"field": f.expr(), "direction": direction}],
                "isDefaultSort": True,
            }
        body["query"] = query
    if "_text" in v.objects:
        objects.update(textbox_objects(v.objects["_text"]))
    if "_button" in v.objects:
        label, target, current = v.objects["_button"]
        objects["text"] = [
            {
                "properties": {
                    "show": lit(True),
                    "text": lit(label),
                    "fontColor": color("#ffffff" if current else INK2),
                    "fontSize": lit(9.0),
                }
            }
        ]
        objects["fill"] = [
            {
                "properties": {
                    "show": lit(True),
                    "fillColor": color(PALETTE[0] if current else "#f1f0ec"),
                }
            }
        ]
        objects["icon"] = [{"properties": {"show": lit(False)}}]
        objects["outline"] = [{"properties": {"show": lit(False)}}]
        body["visualContainerObjects"] = {
            "visualLink": [
                {
                    "properties": {
                        "show": lit(True),
                        "type": lit("PageNavigation"),
                        "navigationSection": lit(target),
                    }
                }
            ]
        }
    if "_slicer_mode" in v.objects:
        objects["data"] = [{"properties": {"mode": lit(v.objects["_slicer_mode"])}}]
        objects["header"] = [{"properties": {"show": lit(False)}}]
    if v.vtype == "card":
        objects["labels"] = [{"properties": {"fontSize": lit(20.0), "color": color(INK)}}]
        objects["categoryLabels"] = [{"properties": {"show": lit(False)}}]
    if (
        "_heatmap" in v.objects
    ):  # cohort heatmap: sequential blue ramp, no colour for censored (blank) cells
        meas: rs.F = v.objects["_heatmap"]
        objects["values"] = [
            {
                "properties": {
                    "backColor": {
                        "solid": {
                            "color": {
                                "expr": {
                                    "FillRule": {
                                        "Input": meas.expr(),
                                        "FillRule": {
                                            "linearGradient2": {
                                                "min": {
                                                    "color": {"Literal": {"Value": "'#cde2fb'"}}
                                                },
                                                "max": {
                                                    "color": {"Literal": {"Value": "'#184f95'"}}
                                                },
                                                "nullColoringStrategy": {
                                                    "strategy": {"Literal": {"Value": "'noColor'"}}
                                                },
                                            }
                                        },
                                    }
                                }
                            }
                        }
                    }
                },
                "selector": {
                    "data": [{"dataViewWildcard": {"matchingOption": 1}}],
                    "metadata": meas.query_ref,
                },
            }
        ]
    if objects:
        body["objects"] = objects
    vco = container_objects(v)
    if vco:
        body.setdefault("visualContainerObjects", {}).update(vco)
    if v.vtype not in ("textbox", "actionButton"):
        body["drillFilterOtherVisuals"] = True
    return {
        "$schema": S_VISUAL,
        "name": v.name,
        "position": {
            "x": v.x,
            "y": v.y,
            "z": z * 1000,
            "width": v.w,
            "height": v.h,
            "tabOrder": z * 1000,
        },
        "visual": body,
    }


def page_json(p: rs.Page) -> dict[str, Any]:
    out: dict[str, Any] = {
        "$schema": S_PAGE,
        "name": p.name,
        "displayName": p.display,
        "displayOption": "FitToPage",
        "height": rs.H,
        "width": rs.W,
        "objects": {
            "background": [{"properties": {"color": color(SURFACE), "transparency": lit(0.0)}}]
        },
    }
    if p.drillthrough is not None:
        filter_name = f"drill_{p.name}"
        out["pageBinding"] = {
            "name": f"binding_{p.name}",
            "type": "Drillthrough",
            "parameters": [
                {
                    "name": f"param_{p.name}",
                    "boundFilter": filter_name,
                    "fieldExpr": p.drillthrough.expr(),
                }
            ],
        }
        out["filterConfig"] = {
            "filters": [
                {
                    "name": filter_name,
                    "field": p.drillthrough.expr(),
                    "type": "Categorical",
                    "howCreated": "Drillthrough",
                }
            ]
        }
    if p.hidden:
        out["visibility"] = "HiddenInViewMode"
    return out


def theme() -> dict[str, Any]:
    return {
        "name": "MGIP",
        "dataColors": PALETTE,
        "background": SURFACE,
        "foreground": INK,
        "tableAccent": PALETTE[0],
        "good": "#0ca30c",
        "neutral": "#fab219",
        "bad": "#d03b3b",
        "maximum": "#184f95",
        "center": "#86b6ef",
        "minimum": "#cde2fb",
        "textClasses": {
            "callout": {"fontSize": 20, "fontFace": "Segoe UI Semibold", "color": INK},
            "title": {"fontSize": 11, "fontFace": "Segoe UI Semibold", "color": INK},
            "header": {"fontSize": 10, "fontFace": "Segoe UI Semibold", "color": INK},
            "label": {"fontSize": 9, "fontFace": "Segoe UI", "color": INK2},
        },
        "visualStyles": {
            "*": {
                "*": {
                    "background": [{"show": True, "color": {"solid": {"color": "#ffffff"}}}],
                    "border": [{"show": True, "color": {"solid": {"color": GRID}}, "radius": 6}],
                    "categoryAxis": [
                        {"gridlineShow": False, "labelColor": {"solid": {"color": INK2}}}
                    ],
                    "valueAxis": [
                        {
                            "gridlineColor": {"solid": {"color": GRID}},
                            "labelColor": {"solid": {"color": INK2}},
                        }
                    ],
                    "legend": [
                        {"show": True, "position": "Top", "labelColor": {"solid": {"color": INK2}}}
                    ],
                }
            }
        },
    }


def build_report() -> dict[Path, Any]:
    files: dict[Path, Any] = {}
    d = RPT_DIR / "definition"
    files[RPT_DIR / "definition.pbir"] = {
        "$schema": S_PBIR,
        "version": "4.0",
        "datasetReference": {"byPath": {"path": f"../{NAME}.SemanticModel"}},
    }
    files[d / "version.json"] = {"$schema": S_VERSION, "version": "2.0.0"}
    files[d / "report.json"] = {
        "$schema": S_REPORT,
        "themeCollection": {
            "customTheme": {
                "name": THEME_FILE,
                "reportVersionAtImport": "5.59",
                "type": "RegisteredResources",
            }
        },
        "resourcePackages": [
            {
                "name": "RegisteredResources",
                "type": "RegisteredResources",
                "items": [{"name": THEME_FILE, "path": THEME_FILE, "type": "CustomTheme"}],
            }
        ],
        "settings": {
            "useStylableVisualContainerHeader": True,
            "exportDataMode": "AllowSummarized",
            "defaultDrillFilterOtherVisuals": True,
        },
    }
    pages = rs.pages()
    files[d / "pages" / "pages.json"] = {
        "$schema": S_PAGES,
        "pageOrder": [p.name for p in pages],
        "activePageName": pages[0].name,
    }
    for p in pages:
        files[d / "pages" / p.name / "page.json"] = page_json(p)
        for z, v in enumerate(p.visuals, 1):
            files[d / "pages" / p.name / "visuals" / v.name / "visual.json"] = visual_json(v, z)
    files[RPT_DIR / "StaticResources" / "RegisteredResources" / THEME_FILE] = theme()
    return files


# ===================================================================================== validation
def registry() -> Registry:
    reg: Registry = Registry()
    for path in SCHEMAS.rglob("*.json"):
        uri = WEB + path.relative_to(SCHEMAS).as_posix()
        reg = reg.with_resource(
            uri, Resource.from_contents(json.loads(path.read_text(encoding="utf-8")))
        )
    return reg


def validate(files: dict[Path, Any], reg: Registry) -> list[str]:
    problems = []
    for path, obj in files.items():
        uri = obj.get("$schema") if isinstance(obj, dict) else None
        if not uri:
            continue
        schema = reg.contents(uri)
        for err in Draft7Validator(schema, registry=reg).iter_errors(obj):
            where = "/".join(str(x) for x in err.absolute_path)
            problems.append(f"{path.relative_to(ROOT)} @{where}: {err.message[:240]}")
    return problems


def check_report(files: dict[Path, Any], model: dict[str, Any]) -> list[str]:
    """Every field a visual uses must exist in the model; every page has unique visual names."""
    tables = {t["name"]: t for t in model["model"]["tables"]}
    cols = {t: {c["name"] for c in tables[t]["columns"]} for t in tables}
    measures = {x["name"] for x in tables[rs.MEASURES_TABLE]["measures"]}
    problems = []
    for page in rs.pages():
        names = [v.name for v in page.visuals]
        if len(names) != len(set(names)):
            problems.append(f"page {page.name}: duplicate visual names")
        for v in page.visuals:
            if v.x + v.w > rs.W or v.y + v.h > rs.H:
                problems.append(f"{page.name}/{v.name}: outside the {rs.W}x{rs.H} canvas")
            fields = [f for fs in v.roles.values() for f in fs]
            if isinstance(v.subtitle, rs.F):
                fields.append(v.subtitle)
            if v.sort:
                fields.append(v.sort[0])
            if page.drillthrough is not None:
                fields.append(page.drillthrough)
            for f in fields:
                ok = f.prop in measures if f.is_measure else f.prop in cols.get(f.table, set())
                if not ok:
                    problems.append(f"{page.name}/{v.name}: unknown field {f.query_ref}")
    return problems


def model_docs(model: dict[str, Any]) -> str:
    """docs/POWERBI_MODEL.md, generated from the same spec as the PBIP (cannot drift from it)."""
    out = [
        "# Power BI Semantic Model and Report Reference (generated)",
        "",
        "> Generated by `powerbi/build/build_pbip.py` from `model_spec.py` and `report_spec.py`. "
        "Do not edit by hand. SYNTHETIC data.",
        "",
        "## Relationship diagram",
        "",
        "```mermaid",
        "erDiagram",
    ]
    for r in MODEL.relationships:
        label = f"{r.from_column} to {r.to_column}" + ("" if r.active else " (inactive)")
        out.append(f'    {r.to_table} ||--o{{ {r.from_table} : "{label}"')
    out += [
        "```",
        "",
        "All relationships are many-to-one, single direction (dimension filters fact). No many-to-many, no "
        "bidirectional filters. Product is deliberately not related to Seller (ambiguous path). Snapshot tables "
        "(customer as-of views, risk history) are not related to Date: they have their own as-of/snapshot slicers.",
        "",
        "## Tables (Import mode, source = PostgreSQL `mart` via `mgip_bi`)",
        "",
    ]
    for t in MODEL.tables:
        out += [
            f"### {t.name} ← `mart.{t.mart_object}`",
            "",
            t.description,
            "",
            "| Column | Source | Type | Visible | Format |",
            "|---|---|---|---|---|",
        ]
        out += [
            f"| {c.name} | `{c.source}` | {c.dtype} | {'no' if c.hidden else 'yes'} | {c.fmt or ''} |"
            for c in t.columns
        ]
        out.append("")
    out += [
        "## Measures",
        "",
        "| Folder | Measure | Format | Definition | DAX |",
        "|---|---|---|---|---|",
    ]
    for ms in sorted(MODEL.measures, key=lambda x: (x.folder, x.name)):
        dax = ms.expression.replace("|", "\\|")
        out.append(f"| {ms.folder} | {ms.name} | `{ms.fmt}` | {ms.description} | `{dax}` |")
    out += ["", "## Pages and visuals (source mapping)", ""]
    tables = {t.name: t for t in MODEL.tables}
    for p in rs.pages():
        out += [
            f"### {p.display}" + (" (drill-through, hidden)" if p.hidden else ""),
            "",
            "| Visual | Type | Fields | Mart sources |",
            "|---|---|---|---|",
        ]
        for v in p.visuals:
            if v.vtype in ("textbox", "actionButton"):
                continue
            fields = [f for fs in v.roles.values() for f in fs]
            srcs = sorted(
                {
                    f"`mart.{tables[f.table].mart_object}`"
                    for f in fields
                    if not f.is_measure and f.table in tables
                }
            )
            names = ", ".join(
                f"[{f.prop}]" if f.is_measure else f"{f.table}[{f.prop}]" for f in fields
            )
            out.append(
                f"| {v.title or v.name} | {v.vtype} | {names} | {', '.join(srcs) or 'measures (see above)'} |"
            )
        out.append("")
    return "\n".join(out)


def main() -> int:
    model = build_model()
    problems = check_model(model)
    files = build_report()
    problems += check_report(files, model)
    reg = registry()
    pbism = {"$schema": S_PBISM, "version": "1.0", "settings": {}}
    problems += validate({**files, SM_DIR / "definition.pbism": pbism}, reg)
    if problems:
        print(f"{len(problems)} problem(s):")
        for p in problems[:80]:
            print("  -", p)
        return 1
    for d in (SM_DIR, RPT_DIR):
        if d.exists():
            for sub in ("definition", "StaticResources"):
                shutil.rmtree(d / sub, ignore_errors=True)
    write_json(SM_DIR / "model.bim", model)
    write_json(SM_DIR / "definition.pbism", pbism)
    for path, obj in files.items():
        write_json(path, obj)
    write_json(
        ROOT / f"{NAME}.pbip",
        {
            "$schema": WEB + "fabric/pbip/pbipProperties/1.0.0/schema.json",
            "version": "1.0",
            "artifacts": [{"report": {"path": f"{NAME}.Report"}}],
            "settings": {"enableAutoRecovery": True},
        },
    )
    (ROOT / ".gitignore").write_text(
        "**/.pbi/localSettings.json\n**/.pbi/cache.abf\n", encoding="utf-8"
    )
    (ROOT.parent / "docs" / "POWERBI_MODEL.md").write_text(model_docs(model), encoding="utf-8")
    n_vis = sum(len(p.visuals) for p in rs.pages())
    n_tab = len(model["model"]["tables"])
    print(
        f"OK: {n_tab} tables, {len(model['model']['relationships'])} relationships, "
        f"{len(MODEL.measures)} measures, {len(rs.pages())} pages, {n_vis} visuals; "
        f"{len(files) + 1} report/model JSON files schema-valid"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
