"""Frozen encoder identities and shapes for the measured benchmark."""

FEATURE_CONTRACT = {
    "encoder": "esm2_t33_650M_UR50D",
    "layer": 33,
    "width": 1280,
    "max_length": 1023,
    "dtype": "float32",
}
ESMC_CONTRACT = {
    "encoder": "esmc_600m",
    "revision": "5e366569e675ad5ae3512f66bf0b53ffe80ee83e",
    "layer": 36,
    "width": 1152,
    "max_length": 1023,
    "dtype": "float32",
}
PROSTT5_CONTRACT = {
    "encoder": "prostt5_aa2fold",
    "revision": "d7d097d5bf9a993ab8f68488b4681d6ca70db9e5",
    "prefix": "<AA2fold>",
    "layer": 24,
    "width": 1024,
    "max_length": 1023,
    "compute_dtype": "bfloat16",
    "dtype": "float32",
}
PROTEIN_CONTRACTS = {c["encoder"]: c for c in (FEATURE_CONTRACT, ESMC_CONTRACT, PROSTT5_CONTRACT)}
GRAPH_CONTRACT = {"featurizer": "chemprop2.2.1-default-v2", "atom_dim": 72, "bond_dim": 14}


KERMT_CONTRACT = {
    "encoder": "NV-KERMT-70M-v2",
    "source": "e402473376ace30fa0092dad0578a88bf7f67287",
    "revision": "7df5eb3179235fdea1e8124db73215da33d77dce",
    "weights": "e9e6649bc96503fbdb3023e312764ecbbbafd686d9a62865a1fec9466cea6be3",
    "readout": "mean(atom_from_atom,atom_from_bond),per_molecule",
    "width": 800,
    "dtype": "float32",
}


PROTEIN_CONTRACTS.update(
    {
        "esm2150": {
            "compute_dtype": "bfloat16",
            "dtype": "float32",
            "encoder": "esm2150",
            "layer": 30,
            "max_length": 1023,
            "repo": "facebook/esm2_t30_150M_UR50D",
            "revision": "a695f6045e2e32885fa60af20c13cb35398ce30c",
            "width": 640,
        },
        "esm23b": {
            "compute_dtype": "bfloat16",
            "dtype": "float32",
            "encoder": "esm23b",
            "layer": 36,
            "max_length": 1023,
            "repo": "facebook/esm2_t36_3B_UR50D",
            "revision": "476b639933c8baad5ad09a60ac1a87f987b656fc",
            "width": 2560,
        },
        "esmc300": {
            "compute_dtype": "bfloat16",
            "dtype": "float32",
            "encoder": "esmc300",
            "layer": 30,
            "max_length": 1023,
            "repo": "biohub/ESMC-300M",
            "revision": "96a2d8d61654ac0c08881be44da6c867686449b9",
            "width": 960,
        },
        "esmc6b": {
            "compute_dtype": "bfloat16",
            "dtype": "float32",
            "encoder": "esmc6b",
            "layer": 80,
            "max_length": 1023,
            "repo": "biohub/ESMC-6B",
            "revision": "af1602ba7406f521b11bf8f81d52af378cde09e4",
            "width": 2560,
        },
    }
)

ATOM_CONTRACTS = {
    "chemeleon": {
        "dtype": "float32",
        "encoder": "CheMeleon-BondMessagePassing",
        "featurizer": "chemprop2.2.1-default-v2",
        "readout": "native per-atom output, frozen eval mode",
        "weights": "c376624d3407204e780a0ed13a9ac097cc9bb1c13ef89cdbc633c1715c183651",
        "width": 2048,
    },
    "molebert": {
        "dtype": "float32",
        "encoder": "Mole-BERT",
        "readout": "frozen final GIN per atom",
        "source": "2feff8a33e3634b66b7408e2e2780fc9d960909f",
        "weights": "375cd40af9f21d2a92ed1acbdea9efad14254c36703bb0e3a7e433e09e624ce1",
        "width": 300,
    },
}
ATOM_CONTRACTS["kermt"] = KERMT_CONTRACT
