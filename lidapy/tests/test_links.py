from lidapy.utils import Link, Node, link_nodes


class _N(Node):
    @classmethod
    def similarity_function(cls, a, b):
        return 0.9


def test_link_nodes_is_idempotent():
    a, b = _N("a", 1.0), _N("b", 0.5)
    first = link_nodes(a, b)
    for _ in range(5):
        assert link_nodes(a, b) is first
        assert link_nodes(b, a) is first
    assert a.links == [first] and b.links == [first]


def test_link_equality_by_endpoint_identity():
    a, b, a_twin = _N("a", 1.0), _N("b", 1.0), _N("a", 1.0)
    assert Link([a, b]) == Link([b, a], strength=0.1)
    assert Link([a, b]) != Link([a_twin, b])
    assert len({Link([a, b]), Link([b, a])}) == 1
    assert a in Link([a, b]) and a_twin not in Link([a, b])


def test_combine_nodes_dedupes_links():
    a, b, c = _N("a", 1.0), _N("b", 1.0), _N("c", 1.0)
    ab = link_nodes(a, b)
    link_nodes(b, c)
    combined = Node.combine_nodes([a, b])
    assert combined.links.count(ab) == 1 and len(combined.links) == 2


def _csm_with_clique(n):
    from lidapy.csm import CurrentSituationalModel
    csm = CurrentSituationalModel()
    nodes = [_N(str(i), 1.0) for i in range(n)]
    for i, a in enumerate(nodes):
        for b in nodes[i + 1:]:
            link_nodes(a, b)
    for node in nodes:
        csm.add_node(node)
    return csm, nodes


def test_spreading_stays_bounded_in_dense_clique():
    csm, nodes = _csm_with_clique(10)
    for _ in range(100):
        csm.run_activation_pass()
        assert all(0.0 <= n.activation <= 1.0 for n in nodes)


def test_spreading_is_synchronous():
    from lidapy.csm import CurrentSituationalModel
    csm = CurrentSituationalModel(spread_rate=0.5)
    a, b, c = _N("a", 1.0), _N("b", 0.0), _N("c", 0.0)
    link_nodes(a, b)
    link_nodes(b, c)
    for node in (a, b, c):
        csm.add_node(node)
    csm.run_activation_pass()
    # b gains from a, but c must see b's activation from before the pass, which was 0.
    assert b.activation > 0.0
    assert c.activation == 0.0


def test_normalized_spread_ignores_degree():
    from lidapy.csm import CurrentSituationalModel
    csm = CurrentSituationalModel()
    hub, leaf = _N("hub", 0.0), _N("leaf", 0.0)
    others = [_N(str(i), 0.5) for i in range(5)]
    for o in others:
        link_nodes(hub, o)
    link_nodes(leaf, others[0])
    for node in [hub, leaf, *others]:
        csm.add_node(node)
    csm.run_activation_pass()
    assert abs(hub.activation - leaf.activation) < 1e-12
