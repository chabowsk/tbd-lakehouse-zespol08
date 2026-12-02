import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import datetime as dt
    import hashlib
    import re

    import marimo as mo
    import pandas as pd

    # Register our user for the lab helpers (README, task 2 step 4).
    from tbd_lakehouse.lab import engines
    engines.DEMO_ROLES["MARKETING_USER"] = "MARKETING"

    from tbd_lakehouse.lab.engines import duckdb_df, snowflake_df_as, spark_df

    mo.md(
        """
        # Zespół 08 – rola MARKETING i maskowanie

        **Scenariusz:** marketing może segmentować klientów, ale nie może ich zidentyfikować.
        Rola `MARKETING` (użytkownik `MARKETING_USER`) dostała własną gałąź w politykach
        `MP_PII_STRING` i `MP_PII_DATE`, przypiętych do tagu `GOVERNANCE.PII_TYPE`.

        Notebook czyta te same wiersze jako `PII_ADMIN_USER` (surowe dane) i jako `MARKETING_USER`,
        w Snowflake i w Sparku (Horizon Scan Plan), i sprawdza w kodzie, że każda zamaskowana wartość
        równa się naszej funkcji zastosowanej do surowej wartości.
        """
    )
    return dt, duckdb_df, hashlib, mo, pd, re, snowflake_df_as, spark_df


@app.cell
def _(dt, hashlib, mo, re):
    def _na(v):
        return v is None or (isinstance(v, float) and v != v)

    def m_hide(v):  # NAME, PHONE: '***'
        return "***"

    def m_email_pseudonym(v):  # EMAIL (own idea): LEFT(SHA2(LOWER(val)), 12) || '@' || SPLIT_PART(val, '@', 2)
        if _na(v):
            return None
        return hashlib.sha256(v.lower().encode("utf-8")).hexdigest()[:12] + "@" + (v.split("@") + [""])[1]

    def m_first2(v):  # ADDRESS: LEFT(val, 2) || REPEAT('*', GREATEST(LENGTH(val) - 2, 0))
        return None if _na(v) else v[:2] + "*" * max(len(v) - 2, 0)

    def m_year_only(v):  # DOB: DATE_FROM_PARTS(YEAR(val), 1, 1)
        return None if _na(v) else dt.date(v.year, 1, 1)

    def m_network16(v):  # IP: first two octets + '.0.0'
        if _na(v):
            return None
        p = v.split(".") + ["", ""]
        return f"{p[0]}.{p[1]}.0.0"

    def m_every_second(v):  # CARD: REGEXP_REPLACE(val, '(.).', '\\1*')
        return None if _na(v) else re.sub(r"(.).", r"\1*", v)

    MARKETING_RULES = {
        "first_name": m_hide, "last_name": m_hide, "email": m_email_pseudonym, "phone": m_hide,
        "date_of_birth": m_year_only, "street": m_first2, "postal_code": m_first2,
        "card_last4": m_every_second, "ip_address": m_network16,
        "shipping_street": m_first2, "shipping_postal_code": m_first2,
    }

    mo.md(
        """
        ## Projekt masek dla MARKETING

        | PII_TYPE | Funkcja | Przykład | Dlaczego |
        |---|---|---|---|
        | NAME | pełne ukrycie `'***'` | `Jan` → `***` | imię i nazwisko nie są potrzebne do segmentacji |
        | EMAIL | **własna:** pseudonim SHA2 + domena | `jan@wp.pl` → `23f389241da2@wp.pl` | segment po domenie; ten sam e-mail daje ten sam pseudonim, więc można liczyć unikalnych klientów |
        | PHONE | pełne ukrycie `'***'` | `+48 600 100 200` → `***` | niepotrzebny |
        | ADDRESS | pierwsze 2 znaki + gwiazdki | `00-950` → `00****` | region kodu pocztowego jako segment |
        | DOB | tylko rok | `1987-06-14` → `1987-01-01` | grupy wiekowe |
        | IP | tylko sieć /16 | `10.1.2.3` → `10.1.0.0` | przybliżona lokalizacja |
        | CARD | **co drugi znak** | `1234` → `1*3*` | funkcja wymagana w README |

        Sześć różnych funkcji, w tym „co drugi znak” i własna (pseudonim e-maila).
        """
    )
    return MARKETING_RULES, m_hide, m_year_only


@app.cell
def _(mo, pd):
    def _same(a, b):
        a_na = a is None or (isinstance(a, float) and a != a)
        b_na = b is None or (isinstance(b, float) and b != b)
        return (a_na and b_na) or (not a_na and not b_na and a == b)

    def check(raw, masked, key, rules, keep):
        """PASS/FAIL per column: masked value == rule(raw value); non-PII columns must be unchanged."""
        m = raw.merge(masked, on=key, suffixes=("_raw", "_masked"))
        rows = []
        for col, f in list(rules.items()) + [(c, None) for c in keep]:
            expected = [v if f is None else f(v) for v in m[f"{col}_raw"]]
            ok = [_same(e, a) for e, a in zip(expected, m[f"{col}_masked"])]
            rows.append({
                "kolumna": col,
                "funkcja": "bez zmian (nie PII)" if f is None else f.__name__,
                "wiersze": len(m),
                "niezgodne": len(ok) - sum(ok),
                "wynik": "PASS" if len(m) > 0 and all(ok) else "FAIL",
            })
        return pd.DataFrame(rows)

    def lower_cols(df):
        df.columns = [c.lower() for c in df.columns]
        return df

    def show(df):
        """Whole table in the static HTML/PDF export (marimo embeds only one page)."""
        return mo.ui.table(df, page_size=100, selection=None)

    return check, lower_cols, show


@app.cell
def _(MARKETING_RULES, check, lower_cols, mo, show, snowflake_df_as, spark_df):
    _ids = snowflake_df_as(
        "SELECT customer_id FROM LAKEHOUSE.SILVER.CUSTOMERS_CURRENT ORDER BY customer_id LIMIT 10", "PII_ADMIN_USER"
    )["CUSTOMER_ID"].tolist()
    _in = ", ".join(f"'{i}'" for i in _ids)
    cust_cols = "customer_id, first_name, last_name, email, phone, date_of_birth, street, postal_code, city, country"
    _tpl = f"SELECT {cust_cols} FROM {{db}}.SILVER.CUSTOMERS_CURRENT WHERE customer_id IN ({_in}) ORDER BY customer_id"

    cust_sf_raw = lower_cols(snowflake_df_as(_tpl.format(db="LAKEHOUSE"), "PII_ADMIN_USER"))
    cust_sf_mkt = lower_cols(snowflake_df_as(_tpl.format(db="LAKEHOUSE"), "MARKETING_USER"))
    cust_sp_raw = lower_cols(spark_df(_tpl, "PII_ADMIN_USER"))
    cust_sp_mkt = lower_cols(spark_df(_tpl, "MARKETING_USER"))

    _rules = {c: f for c, f in MARKETING_RULES.items() if c in cust_cols.split(", ")}
    cust_check = check(cust_sf_raw, cust_sf_mkt, "customer_id", _rules, ["city", "country"]).assign(silnik="Snowflake")
    cust_check_sp = check(cust_sp_raw, cust_sp_mkt, "customer_id", _rules, ["city", "country"]).assign(silnik="Spark (Horizon)")

    mo.vstack([
        mo.md("## SILVER.CUSTOMERS_CURRENT (ścieżka batch)"),
        mo.md("**Snowflake jako PII_ADMIN_USER (surowe)**"), show(cust_sf_raw),
        mo.md("**Snowflake jako MARKETING_USER**"), show(cust_sf_mkt),
        mo.md("**Spark (Horizon Scan Plan) jako PII_ADMIN_USER (surowe)**"), show(cust_sp_raw),
        mo.md("**Spark (Horizon Scan Plan) jako MARKETING_USER**"), show(cust_sp_mkt),
    ])
    return cust_check, cust_check_sp


@app.cell
def _(cust_check, cust_check_sp, mo, pd, show):
    _res = pd.concat([cust_check, cust_check_sp], ignore_index=True)
    _ok = (_res["wynik"] == "PASS").all()
    mo.vstack([
        mo.md("### Sprawdzenie masek: CUSTOMERS_CURRENT"),
        mo.callout(mo.md("**Wszystkie kolumny: PASS**" if _ok else "**Są kolumny FAIL**"), kind="success" if _ok else "danger"),
        show(_res),
    ])


@app.cell
def _(MARKETING_RULES, check, lower_cols, mo, show, snowflake_df_as, spark_df):
    _ids = snowflake_df_as(
        "SELECT order_id FROM LAKEHOUSE.SILVER.ORDERS_LATEST WHERE card_last4 IS NOT NULL ORDER BY order_id LIMIT 10",
        "PII_ADMIN_USER",
    )["ORDER_ID"].tolist()
    _in = ", ".join(f"'{i}'" for i in _ids)
    ord_cols = "order_id, status, card_last4, ip_address, shipping_street, shipping_postal_code, shipping_city, shipping_country"
    _tpl = f"SELECT {ord_cols} FROM {{db}}.SILVER.ORDERS_LATEST WHERE order_id IN ({_in}) ORDER BY order_id"

    ord_sf_raw = lower_cols(snowflake_df_as(_tpl.format(db="LAKEHOUSE"), "PII_ADMIN_USER"))
    ord_sf_mkt = lower_cols(snowflake_df_as(_tpl.format(db="LAKEHOUSE"), "MARKETING_USER"))
    ord_sp_raw = lower_cols(spark_df(_tpl, "PII_ADMIN_USER"))
    ord_sp_mkt = lower_cols(spark_df(_tpl, "MARKETING_USER"))

    _rules = {c: f for c, f in MARKETING_RULES.items() if c in ord_cols.split(", ")}
    _keep = ["shipping_city", "shipping_country"]
    ord_check = check(ord_sf_raw, ord_sf_mkt, "order_id", _rules, _keep).assign(silnik="Snowflake")
    ord_check_sp = check(ord_sp_raw, ord_sp_mkt, "order_id", _rules, _keep).assign(silnik="Spark (Horizon)")

    mo.vstack([
        mo.md("## SILVER.ORDERS_LATEST (ścieżka streaming)"),
        mo.md("**Snowflake jako PII_ADMIN_USER (surowe)**"), show(ord_sf_raw),
        mo.md("**Snowflake jako MARKETING_USER**"), show(ord_sf_mkt),
        mo.md("**Spark (Horizon Scan Plan) jako PII_ADMIN_USER (surowe)**"), show(ord_sp_raw),
        mo.md("**Spark (Horizon Scan Plan) jako MARKETING_USER**"), show(ord_sp_mkt),
    ])
    return ord_check, ord_check_sp


@app.cell
def _(mo, ord_check, ord_check_sp, pd, show):
    _res = pd.concat([ord_check, ord_check_sp], ignore_index=True)
    _ok = (_res["wynik"] == "PASS").all()
    mo.vstack([
        mo.md("### Sprawdzenie masek: ORDERS_LATEST"),
        mo.callout(mo.md("**Wszystkie kolumny: PASS**" if _ok else "**Są kolumny FAIL**"), kind="success" if _ok else "danger"),
        show(_res),
    ])


@app.cell
def _(lower_cols, mo, pd, show, snowflake_df_as, spark_df):
    _sql = "SELECT country, COUNT(*) AS customers FROM {db}.SILVER.CUSTOMERS_CURRENT GROUP BY country ORDER BY country"
    _parts = []
    for _u in ["PII_ADMIN_USER", "MARKETING_USER", "SUPPORT_USER"]:
        _parts.append(lower_cols(snowflake_df_as(_sql.format(db="LAKEHOUSE"), _u)).assign(czytelnik=f"Snowflake / {_u}"))
    _parts.append(lower_cols(spark_df(_sql, "MARKETING_USER")).assign(czytelnik="Spark / MARKETING_USER"))
    rows_by_country = pd.concat(_parts, ignore_index=True).pivot_table(
        index="country", columns="czytelnik", values="customers", aggfunc="sum", fill_value=0
    )

    mo.vstack([
        mo.md(
            """
            ## Które wiersze CUSTOMERS_CURRENT widzi MARKETING i dlaczego

            Tabela ma row access policy `GOVERNANCE.RAP_SUPPORT_COUNTRY` na kolumnie `country`
            (dołączaną przez dbt). Polityka przepuszcza wiersz, gdy `CURRENT_ROLE()` jest na liście
            `all_rows_roles` (`snowflake/governance.tf`) **albo** gdy `CURRENT_USER()` ma ten kraj
            w `GOVERNANCE.SUPPORT_COUNTRY_MAP`.

            Dopisaliśmy `MARKETING` do `all_rows_roles`, bo segmentacja wymaga wszystkich klientów;
            identyfikację blokują maski kolumn, nie filtr wierszy. Dlatego MARKETING widzi tyle samo
            wierszy co PII_ADMIN (w Snowflake i w Sparku), a SUPPORT_USER nadal tylko PL i NL.
            """
        ),
        show(rows_by_country),
    ])


@app.cell
def _(duckdb_df, mo):
    _out = []
    for _t in ["SILVER.CUSTOMERS_CURRENT", "SILVER.ORDERS_LATEST"]:
        try:
            duckdb_df(f"SELECT * FROM {{db}}.{_t} LIMIT 1", "MARKETING_USER")
            _out.append(mo.callout(mo.md(f"`{_t}`: DuckDB odczytał chronioną tabelę – FAIL"), kind="danger"))
        except Exception as _e:
            _out.append(mo.callout(mo.md(f"`{_t}`: **DuckDB odrzucony, zgodnie z oczekiwaniem (PASS)** – `{str(_e)[:200]}`"), kind="success"))
    mo.vstack([mo.md("## DuckDB nadal odrzucany (jako MARKETING_USER)")] + _out)


@app.cell
def _(check, lower_cols, m_hide, m_year_only, mo, re, show, snowflake_df_as):
    def s_name(v):  # LEFT(val, 1) || '***'
        return None if v is None else v[:1] + "***"

    def s_email(v):  # '***@' || SPLIT_PART(val, '@', 2)
        return None if v is None else "***@" + (v.split("@") + [""])[1]

    def s_phone(v):  # '***' || last 4 digits
        return None if v is None else "***" + re.sub(r"[^0-9]", "", v)[-4:]

    _support_rules = {"first_name": s_name, "last_name": s_name, "email": s_email, "phone": s_phone,
                      "date_of_birth": m_year_only, "street": m_hide, "postal_code": m_hide}

    # The same 40 customers for both readers: ids taken as PII_ADMIN_USER (sees every row).
    _ids = snowflake_df_as(
        "SELECT customer_id FROM LAKEHOUSE.SILVER.CUSTOMERS_CURRENT ORDER BY customer_id LIMIT 40", "PII_ADMIN_USER"
    )["CUSTOMER_ID"].tolist()
    _in = ", ".join(f"'{i}'" for i in _ids)
    _cols = "customer_id, first_name, last_name, email, phone, date_of_birth, street, postal_code, city, country"
    _sql = f"SELECT {_cols} FROM LAKEHOUSE.SILVER.CUSTOMERS_CURRENT WHERE customer_id IN ({_in}) ORDER BY customer_id"

    _raw = lower_cols(snowflake_df_as(_sql, "PII_ADMIN_USER"))
    _sup = lower_cols(snowflake_df_as(_sql, "SUPPORT_USER"))
    support_check = check(_raw, _sup, "customer_id", _support_rules, ["city", "country"])
    _countries = sorted(_sup["country"].unique().tolist())
    _expected_rows = int(_raw["country"].isin(["PL", "NL"]).sum())
    _rows_ok = set(_countries) <= {"PL", "NL"} and len(_sup) == _expected_rows
    _ok = _rows_ok and (support_check["wynik"] == "PASS").all()

    mo.vstack([
        mo.md("## SUPPORT_USER widzi to samo co przed zmianą"),
        mo.callout(mo.md(f"Z tych samych {len(_raw)} klientów SUPPORT_USER widzi {len(_sup)} – tylko kraje {_countries}; "
                         f"oczekiwano {_expected_rows} (klienci z PL i NL) – **{'PASS' if _rows_ok else 'FAIL'}**"),
                   kind="success" if _rows_ok else "danger"),
        mo.callout(mo.md("**Maski SUPPORT bez zmian: PASS**" if _ok else "**Maski SUPPORT: FAIL**"), kind="success" if _ok else "danger"),
        show(support_check),
        show(_sup),
    ])


if __name__ == "__main__":
    app.run()
