"""Compiled results are checked against pandas code that shares nothing with the compiler."""

import pandas as pd
import pytest

from ontology_agent.query import Engine, QueryError


@pytest.fixture(scope="module")
def engine(onto, con):
    return Engine(onto, con)


@pytest.fixture(scope="module")
def raw(con):
    names = ["orders", "order_items", "order_reviews", "customers", "sellers"]
    return {name: con.execute(f"SELECT * FROM {name}").df() for name in names}


def value(engine, metric, **query):
    return engine.query({"metrics": [metric], **query}).rows[0][-1]


def late_flags(raw):
    orders = raw["orders"]
    done = orders[(orders.order_status == "delivered") & orders.order_delivered_customer_date.notna()].copy()
    done["late"] = done.order_delivered_customer_date.dt.normalize() > done.order_estimated_delivery_date.dt.normalize()
    return done


def test_late_orders_ignore_the_hour_on_the_promised_day(engine, raw):
    done = late_flags(raw)
    assert value(engine, "late_orders") == done.late.sum()
    by_timestamp = (done.order_delivered_customer_date > done.order_estimated_delivery_date).sum()
    assert by_timestamp > done.late.sum()


def test_rate_and_average(engine, raw):
    done = late_flags(raw)
    assert value(engine, "late_rate") == pytest.approx(done.late.mean())
    days = done.order_delivered_customer_date.dt.normalize() - done.order_purchase_timestamp.dt.normalize()
    assert value(engine, "avg_delivery_days") == pytest.approx(days.dt.days.mean())


def test_customers_are_people_not_orders(engine, raw):
    assert value(engine, "customers") == raw["customers"].customer_unique_id.nunique()


def test_revenue_skips_canceled_orders(engine, raw):
    items = raw["order_items"].merge(raw["orders"], on="order_id")
    valid = items[~items.order_status.isin(["canceled", "unavailable"])]
    assert value(engine, "revenue") == pytest.approx(valid.price.sum())


def test_joins_do_not_inflate_results(engine, raw):
    """An order with several items from one seller must count once for that seller."""
    done = late_flags(raw)
    pairs = raw["order_items"][["order_id", "seller_id"]].drop_duplicates().merge(done, on="order_id")
    expected = pairs[pairs.late].groupby("seller_id").size()
    rows = engine.query({"metrics": ["late_orders"], "group_by": ["Seller.seller_id"], "limit": 50}).rows
    assert len(rows) == 50
    assert all(expected[seller] == count for seller, count in rows)
    assert rows[0][1] == expected.max()


def test_average_review_by_seller_state(engine, raw):
    pairs = raw["order_items"].merge(raw["sellers"], on="seller_id")[["order_id", "seller_state"]].drop_duplicates()
    expected = pairs.merge(raw["order_reviews"], on="order_id").groupby("seller_state").review_score.mean()
    rows = engine.query({"metrics": ["avg_review_score"], "group_by": ["Seller.state"], "limit": 50}).rows
    assert len(rows) == len(expected)
    assert all(score == pytest.approx(expected[state]) for state, score in rows)


def test_metrics_from_different_objects_line_up(engine):
    both = engine.query({"metrics": ["revenue", "avg_review_score"], "group_by": ["Order.state"], "limit": 50}).rows
    alone = dict(engine.query({"metrics": ["avg_review_score"], "group_by": ["Order.state"], "limit": 50}).rows)
    assert all(score == alone[state] for state, _, score in both)


def test_at_risk_sellers_match_their_definition(engine, raw):
    pairs = raw["order_items"][["order_id", "seller_id"]].drop_duplicates().merge(late_flags(raw), on="order_id")
    stats = pairs.groupby("seller_id").late.agg(["size", "mean"])
    expected = ((stats["size"] >= 30) & (stats["mean"] >= 0.15)).sum()
    assert value(engine, "sellers", rules=["Seller.is_at_risk"]) == expected > 0


def test_having_filters_groups(engine):
    rows = engine.query(
        {
            "metrics": ["late_rate"],
            "group_by": ["Seller.seller_id"],
            "having": [{"metric": "delivered_orders", "op": ">=", "value": 100}],
        }
    ).rows
    for seller, _ in rows:
        filters = [{"property": "Seller.seller_id", "value": seller}]
        assert value(engine, "delivered_orders", filters=filters) >= 100


def test_date_filter_covers_whole_days(engine, raw):
    bought = raw["orders"].order_purchase_timestamp
    filters = [{"property": "Order.purchased_at", "op": "<=", "value": "2017-12-31"}]
    assert value(engine, "orders", filters=filters) == (bought < pd.Timestamp("2018-01-01")).sum()


def test_filter_values_are_never_run_as_sql(engine):
    filters = [{"property": "Seller.city", "value": "x' OR '1'='1"}]
    assert value(engine, "sellers", filters=filters) == 0


@pytest.mark.parametrize(
    ("request_", "message"),
    [
        ({"metrics": ["profit"]}, "Unknown metric 'profit'"),
        ({"metrics": ["orders"], "group_by": ["Order.region"]}, "Order.state"),
        ({"metrics": ["orders"], "rules": ["Order.is_tardy"]}, "Order.is_late"),
        ({"metrics": ["orders"], "filters": [{"property": "Order.status", "value": "late"}]}, "is one of"),
        ({"metrics": ["orders"], "filters": [{"property": "Order.purchased_at", "value": "May"}]}, "needs a date"),
        ({"metrics": ["orders"], "limit": 100000}, "limit"),
        ({"metrics": ["orders"], "sql": "DROP TABLE orders"}, "sql"),
    ],
)
def test_bad_requests_explain_what_to_do(engine, request_, message):
    with pytest.raises(QueryError, match=message):
        engine.query(request_)


def test_get_reports_rules_for_one_object(engine):
    seller = engine.query({"metrics": ["late_orders"], "group_by": ["Seller.seller_id"], "rules": ["Seller.is_at_risk"]})
    found = engine.get("Seller", seller.rows[0][0])
    assert found["rules"] == {"Seller.is_at_risk": True}
    assert engine.get("Seller", "nobody") is None


def test_two_values_for_one_property_mean_either(engine):
    def orders(*states):
        # A second property in between checks that values stay with their own filter.
        filters = [{"property": "Order.state", "value": state} for state in states]
        filters.insert(1, {"property": "Order.purchase_year", "value": 2018})
        return value(engine, "orders", filters=filters)

    assert orders("SP", "RJ") == orders("SP") + orders("RJ") > 0
