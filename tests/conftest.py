import pytest

from ontology_agent import ontology, warehouse


@pytest.fixture(scope="session")
def onto():
    return ontology.load()


@pytest.fixture(scope="session")
def con():
    if not warehouse.DB_PATH.exists():
        pytest.skip("warehouse not built: run python -m ontology_agent.warehouse")
    connection = warehouse.connect()
    yield connection
    connection.close()
