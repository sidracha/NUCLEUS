from nucleus.models.nucleus2_moe import Nucleus2MoE
from nucleus.models.nucleus2_moe_fm import Nucleus2MoEFlowMatchingConcat


class KolmogorovFields:
    expected_fields = ["vorticity"]
    # one Kolmogorov dataset has a single Reynolds number, so the conditioning vector is a constant placeholder
    num_sim_params = 1


class KolmogorovMoE(KolmogorovFields, Nucleus2MoE):
    pass


class KolmogorovMoEFlowMatching(KolmogorovFields, Nucleus2MoEFlowMatchingConcat):
    pass
