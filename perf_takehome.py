"""
# Anthropic's Original Performance Engineering Take-home (Release version)

Copyright Anthropic PBC 2026. Permission is granted to modify and use, but not
to publish or redistribute your solutions so it's hard to find spoilers.

# Task

- Optimize the kernel (in KernelBuilder.build_kernel) as much as possible in the
  available time, as measured by test_kernel_cycles on a frozen separate copy
  of the simulator.

We recommend you look through problem.py next.
"""

from collections import defaultdict
import random
import unittest

from problem import (
    Engine,
    DebugInfo,
    SLOT_LIMITS,
    VLEN,
    N_CORES,
    SCRATCH_SIZE,
    Machine,
    Tree,
    Input,
    HASH_STAGES,
    reference_kernel,
    build_mem_image,
    reference_kernel2,
)


class KernelBuilder:
    def __init__(self):
        self.instrs = []
        self.scratch = {}
        self.scratch_debug = {}
        self.scratch_ptr = 0
        self.const_map = {}

    def debug_info(self):
        return DebugInfo(scratch_map=self.scratch_debug)

    def build(self, slots: list[tuple[Engine, tuple]], vliw: bool = True):
        if not vliw:
            instrs = []
            for engine, slot in slots:
                instrs.append({engine: [slot]})
            return instrs

        instrs = []
        current_instr = defaultdict(list)
        written_scratch = set()

        def get_sources(engine, slot):
            if engine == "valu":
                if slot[0] == "vbroadcast":
                    return {slot[2]}
                elif slot[0] == "multiply_add":
                    return {slot[2] + i for i in range(VLEN)} | \
                           {slot[3] + i for i in range(VLEN)} | \
                           {slot[4] + i for i in range(VLEN)}
                else:
                    return {slot[2] + i for i in range(VLEN)} | {slot[3] + i for i in range(VLEN)}
            elif engine == "alu":
                return {slot[2], slot[3]}
            elif engine == "load":
                if slot[0] in ("load", "vload"):
                    return {slot[2]}
                return set()
            elif engine == "store":
                return {slot[1]} | {slot[2] + i for i in range(VLEN if slot[0] == 'vstore' else 1)}
            elif engine == "flow":
                if slot[0] in ("select", "vselect"):
                    return {slot[2], slot[3], slot[4]}
                elif slot[0] in ("cond_jump", "cond_jump_rel"):
                    return {slot[1]}
                elif slot[0] == "jump_indirect":
                    return {slot[1]}
            return set()

        def get_dests(engine, slot):
            if engine in ("valu", "alu", "load"):
                 if slot[0] not in ("store", "vstore"):
                    length = VLEN if engine == "valu" and slot[0] != "vbroadcast" else 1
                    if slot[0] == 'vbroadcast': length = VLEN
                    if engine == 'load' and slot[0] == 'vload': length = VLEN
                    if engine == 'load' and slot[0] == 'load_offset': return {slot[1]+slot[3]}
                    return {slot[1] + i for i in range(length)}
            elif engine == "flow":
                if slot[0] in ("select", "vselect", "coreid", "add_imm"):
                    return {slot[1] + i for i in range(VLEN if slot[0] == "vselect" else 1)}

            return set()

        def flush_instr():
            nonlocal current_instr, written_scratch
            if any(current_instr.values()):
                instrs.append(dict(current_instr))
            current_instr = defaultdict(list)
            written_scratch = set()
        
        for engine, slot in slots:
            sources = get_sources(engine, slot)
            dests = get_dests(engine, slot)
            
            # Simple dependency check: if we read from a register that's being written in this cycle, flush.
            if not sources.isdisjoint(written_scratch):
                flush_instr()

            # Check for slot limits
            if len(current_instr[engine]) >= SLOT_LIMITS[engine]:
                flush_instr()

            # Check for self-dependency and for writing to a register already written in this cycle.
            if not dests.isdisjoint(written_scratch) or not dests.isdisjoint(sources):
                flush_instr()


            current_instr[engine].append(slot)
            written_scratch.update(dests)

        flush_instr()
        return instrs


    def add(self, engine, slot):
        self.instrs.append({engine: [slot]})

    def alloc_scratch(self, name=None, length=1):
        addr = self.scratch_ptr
        if name is not None:
            self.scratch[name] = addr
            self.scratch_debug[addr] = (name, length)
        self.scratch_ptr += length
        assert self.scratch_ptr <= SCRATCH_SIZE, "Out of scratch space"
        return addr

    def scratch_const(self, val, name=None):
        if val not in self.const_map:
            addr = self.alloc_scratch(name)
            self.add("load", ("const", addr, val))
            self.const_map[val] = addr
        return self.const_map[val]

    def build_hash_parallel(self, batches, hash_const_vecs):
        instrs = []
        for hi, (op1, _, op2, op3, _) in enumerate(HASH_STAGES):
            val1_vec, val3_vec = hash_const_vecs[hi]
            op1_op3_slots = []
            op2_slots = []
            for val_hash_addr, tmp1, tmp2 in batches:
                op1_op3_slots.append((op1, tmp1, val_hash_addr, val1_vec))
                op1_op3_slots.append((op3, tmp2, val_hash_addr, val3_vec))
                op2_slots.append((op2, val_hash_addr, tmp1, tmp2))
            instrs.append({"valu": op1_op3_slots})
            instrs.append({"valu": op2_slots})
        return instrs

    def build_kernel(
        self, forest_height: int, n_nodes: int, batch_size: int, rounds: int
    ):
        """
        Vectorized implementation of the kernel.
        """
        init_vars = [
            "rounds",
            "n_nodes",
            "batch_size",
            "forest_height",
            "forest_values_p",
            "inp_indices_p",
            "inp_values_p",
        ]
        for v in init_vars:
            self.alloc_scratch(v, 1)
        load_tmp = self.alloc_scratch("load_tmp")
        for i, v in enumerate(init_vars):
            self.add("load", ("const", load_tmp, i))
            self.add("load", ("load", self.scratch[v], load_tmp))

        zero_const_vec = self.alloc_scratch("zero_const_vec", VLEN)
        self.add("valu", ("vbroadcast", zero_const_vec, self.scratch_const(0)))
        one_const_vec = self.alloc_scratch("one_const_vec", VLEN)
        self.add("valu", ("vbroadcast", one_const_vec, self.scratch_const(1)))
        two_const_vec = self.alloc_scratch("two_const_vec", VLEN)
        self.add("valu", ("vbroadcast", two_const_vec, self.scratch_const(2)))
        n_nodes_vec = self.alloc_scratch("n_nodes_vec", VLEN)
        self.add("valu", ("vbroadcast", n_nodes_vec, self.scratch["n_nodes"]))

        hash_const_vecs = []
        for _, val1, _, _, val3 in HASH_STAGES:
            val1_vec = self.alloc_scratch(length=VLEN)
            self.add("valu", ("vbroadcast", val1_vec, self.scratch_const(val1)))
            val3_vec = self.alloc_scratch(length=VLEN)
            self.add("valu", ("vbroadcast", val3_vec, self.scratch_const(val3)))
            hash_const_vecs.append((val1_vec, val3_vec))

        self.add("flow", ("pause",))

        body_instrs = []

        # Allocate scratch for 3 parallel batches
        tmp_idx_0 = self.alloc_scratch("tmp_idx_0", VLEN)
        tmp_val_0 = self.alloc_scratch("tmp_val_0", VLEN)
        tmp_node_val_0 = self.alloc_scratch("tmp_node_val_0", VLEN)
        tmp_addr_0 = self.alloc_scratch("tmp_addr_0")
        tmp_addr2_0 = self.alloc_scratch("tmp_addr2_0")
        tmp_addr_vec_0 = self.alloc_scratch("tmp_addr_vec_0", VLEN)
        tmp1_0 = self.alloc_scratch("tmp1_0", VLEN)
        tmp2_0 = self.alloc_scratch("tmp2_0", VLEN)
        tmp3_0 = self.alloc_scratch("tmp3_0", VLEN)
        tmp4_0 = self.alloc_scratch("tmp4_0", VLEN)

        tmp_idx_1 = self.alloc_scratch("tmp_idx_1", VLEN)
        tmp_val_1 = self.alloc_scratch("tmp_val_1", VLEN)
        tmp_node_val_1 = self.alloc_scratch("tmp_node_val_1", VLEN)
        tmp_addr_1 = self.alloc_scratch("tmp_addr_1")
        tmp_addr2_1 = self.alloc_scratch("tmp_addr2_1")
        tmp_addr_vec_1 = self.alloc_scratch("tmp_addr_vec_1", VLEN)
        tmp1_1 = self.alloc_scratch("tmp1_1", VLEN)
        tmp2_1 = self.alloc_scratch("tmp2_1", VLEN)
        tmp3_1 = self.alloc_scratch("tmp3_1", VLEN)
        tmp4_1 = self.alloc_scratch("tmp4_1", VLEN)

        tmp_idx_2 = self.alloc_scratch("tmp_idx_2", VLEN)
        tmp_val_2 = self.alloc_scratch("tmp_val_2", VLEN)
        tmp_node_val_2 = self.alloc_scratch("tmp_node_val_2", VLEN)
        tmp_addr_2 = self.alloc_scratch("tmp_addr_2")
        tmp_addr2_2 = self.alloc_scratch("tmp_addr2_2")
        tmp_addr_vec_2 = self.alloc_scratch("tmp_addr_vec_2", VLEN)
        tmp1_2 = self.alloc_scratch("tmp1_2", VLEN)
        tmp2_2 = self.alloc_scratch("tmp2_2", VLEN)
        tmp3_2 = self.alloc_scratch("tmp3_2", VLEN)
        tmp4_2 = self.alloc_scratch("tmp4_2", VLEN)

        forest_values_p_vec = self.alloc_scratch("forest_values_p_vec", VLEN)

        for round in range(rounds):
            unrolled_limit = batch_size // (VLEN * 3) * (VLEN * 3)

            # Main loop unrolled 3x
            if batch_size >= VLEN * 3:
                for i in range(0, unrolled_limit, VLEN * 3):
                    i_const_0 = self.scratch_const(i)
                    i_const_1 = self.scratch_const(i + VLEN)
                    i_const_2 = self.scratch_const(i + VLEN * 2)

                    body_instrs.append(
                        {
                            "alu": [
                                ("+", tmp_addr_0, self.scratch["inp_indices_p"], i_const_0),
                                ("+", tmp_addr2_0, self.scratch["inp_values_p"], i_const_0),
                                ("+", tmp_addr_1, self.scratch["inp_indices_p"], i_const_1),
                                ("+", tmp_addr2_1, self.scratch["inp_values_p"], i_const_1),
                                ("+", tmp_addr_2, self.scratch["inp_indices_p"], i_const_2),
                                ("+", tmp_addr2_2, self.scratch["inp_values_p"], i_const_2),
                            ],
                            "valu": [
                                ("vbroadcast", forest_values_p_vec, self.scratch["forest_values_p"])
                            ],
                        }
                    )
                    body_instrs.append(
                        {
                            "load": [
                                ("vload", tmp_idx_0, tmp_addr_0),
                                ("vload", tmp_val_0, tmp_addr2_0),
                            ]
                        }
                    )
                    body_instrs.append(
                        {
                            "load": [
                                ("vload", tmp_idx_1, tmp_addr_1),
                                ("vload", tmp_val_1, tmp_addr2_1),
                            ]
                        }
                    )
                    body_instrs.append(
                        {
                            "load": [
                                ("vload", tmp_idx_2, tmp_addr_2),
                                ("vload", tmp_val_2, tmp_addr2_2),
                            ],
                            "valu": [
                                ("+", tmp_addr_vec_0, forest_values_p_vec, tmp_idx_0),
                                ("*", tmp4_0, tmp_idx_0, two_const_vec),
                            ],
                        }
                    )
                    body_instrs.append(
                        {
                            "valu": [
                                ("+", tmp_addr_vec_1, forest_values_p_vec, tmp_idx_1),
                                ("*", tmp4_1, tmp_idx_1, two_const_vec),
                            ]
                        }
                    )
                    body_instrs.append(
                        {
                            "valu": [
                                ("+", tmp_addr_vec_2, forest_values_p_vec, tmp_idx_2),
                                ("*", tmp4_2, tmp_idx_2, two_const_vec),
                            ]
                        }
                    )

                    for vi in range(0, VLEN, 2):
                        body_instrs.append(
                            {
                                "load": [
                                    ("load_offset", tmp_node_val_0, tmp_addr_vec_0, vi),
                                    ("load_offset", tmp_node_val_0, tmp_addr_vec_0, vi + 1),
                                ]
                            }
                        )
                    for vi in range(0, VLEN, 2):
                        body_instrs.append(
                            {
                                "load": [
                                    ("load_offset", tmp_node_val_1, tmp_addr_vec_1, vi),
                                    ("load_offset", tmp_node_val_1, tmp_addr_vec_1, vi + 1),
                                ]
                            }
                        )
                    for vi in range(0, VLEN, 2):
                        body_instrs.append(
                            {
                                "load": [
                                    ("load_offset", tmp_node_val_2, tmp_addr_vec_2, vi),
                                    ("load_offset", tmp_node_val_2, tmp_addr_vec_2, vi + 1),
                                ]
                            }
                        )

                    body_instrs.append(
                        {
                            "valu": [
                                ("^", tmp_val_0, tmp_val_0, tmp_node_val_0),
                                ("^", tmp_val_1, tmp_val_1, tmp_node_val_1),
                                ("^", tmp_val_2, tmp_val_2, tmp_node_val_2),
                            ]
                        }
                    )
                    body_instrs.extend(
                        self.build_hash_parallel(
                            [
                                (tmp_val_0, tmp1_0, tmp2_0),
                                (tmp_val_1, tmp1_1, tmp2_1),
                                (tmp_val_2, tmp1_2, tmp2_2),
                            ],
                            hash_const_vecs,
                        )
                    )

                    body_instrs.append(
                        {
                            "valu": [
                                ("%", tmp1_0, tmp_val_0, two_const_vec),
                                ("%", tmp1_1, tmp_val_1, two_const_vec),
                                ("%", tmp1_2, tmp_val_2, two_const_vec),
                            ]
                        }
                    )
                    body_instrs.append(
                        {
                            "valu": [
                                ("==", tmp1_0, tmp1_0, zero_const_vec),
                                ("==", tmp1_1, tmp1_1, zero_const_vec),
                                ("==", tmp1_2, tmp1_2, zero_const_vec),
                            ]
                        }
                    )
                    body_instrs.append(
                        {"flow": [("vselect", tmp3_0, tmp1_0, one_const_vec, two_const_vec)]}
                    )
                    body_instrs.append(
                        {"flow": [("vselect", tmp3_1, tmp1_1, one_const_vec, two_const_vec)]}
                    )
                    body_instrs.append(
                        {"flow": [("vselect", tmp3_2, tmp1_2, one_const_vec, two_const_vec)]}
                    )
                    body_instrs.append(
                        {
                            "valu": [
                                ("+", tmp_idx_0, tmp4_0, tmp3_0),
                                ("+", tmp_idx_1, tmp4_1, tmp3_1),
                                ("+", tmp_idx_2, tmp4_2, tmp3_2),
                            ]
                        }
                    )
                    body_instrs.append(
                        {
                            "valu": [
                                ("<", tmp1_0, tmp_idx_0, n_nodes_vec),
                                ("<", tmp1_1, tmp_idx_1, n_nodes_vec),
                                ("<", tmp1_2, tmp_idx_2, n_nodes_vec),
                            ]
                        }
                    )
                    body_instrs.append(
                        {"flow": [("vselect", tmp_idx_0, tmp1_0, tmp_idx_0, zero_const_vec)]}
                    )
                    body_instrs.append(
                        {"flow": [("vselect", tmp_idx_1, tmp1_1, tmp_idx_1, zero_const_vec)]}
                    )
                    body_instrs.append(
                        {"flow": [("vselect", tmp_idx_2, tmp1_2, tmp_idx_2, zero_const_vec)]}
                    )
                    body_instrs.append(
                        {
                            "store": [
                                ("vstore", tmp_addr_0, tmp_idx_0),
                                ("vstore", tmp_addr2_0, tmp_val_0),
                            ]
                        }
                    )
                    body_instrs.append(
                        {
                            "store": [
                                ("vstore", tmp_addr_1, tmp_idx_1),
                                ("vstore", tmp_addr2_1, tmp_val_1),
                            ]
                        }
                    )
                    body_instrs.append(
                        {
                            "store": [
                                ("vstore", tmp_addr_2, tmp_idx_2),
                                ("vstore", tmp_addr2_2, tmp_val_2),
                            ]
                        }
                    )
            
            # Cleanup loop for remaining batches
            for i in range(unrolled_limit, batch_size, VLEN):
                i_const = self.scratch_const(i)
                body_instrs.append(
                    {
                        "alu": [
                            ("+", tmp_addr_0, self.scratch["inp_indices_p"], i_const),
                            ("+", tmp_addr2_0, self.scratch["inp_values_p"], i_const),
                        ],
                        "valu": [
                            ("vbroadcast", forest_values_p_vec, self.scratch["forest_values_p"])
                        ],
                    }
                )
                body_instrs.append(
                    {"load": [("vload", tmp_idx_0, tmp_addr_0), ("vload", tmp_val_0, tmp_addr2_0)]}
                )
                body_instrs.append(
                    {
                        "valu": [
                            ("+", tmp_addr_vec_0, forest_values_p_vec, tmp_idx_0),
                            ("*", tmp4_0, tmp_idx_0, two_const_vec),
                        ]
                    }
                )
                for vi in range(0, VLEN, 2):
                    body_instrs.append(
                        {
                            "load": [
                                ("load_offset", tmp_node_val_0, tmp_addr_vec_0, vi),
                                ("load_offset", tmp_node_val_0, tmp_addr_vec_0, vi + 1),
                            ]
                        }
                    )
                body_instrs.append({"valu": [("^", tmp_val_0, tmp_val_0, tmp_node_val_0)]})
                body_instrs.extend(
                    self.build_hash_parallel(
                        [(tmp_val_0, tmp1_0, tmp2_0)],
                        hash_const_vecs,
                    )
                )
                body_instrs.append({"valu": [("%", tmp1_0, tmp_val_0, two_const_vec)]})
                body_instrs.append({"valu": [("==", tmp1_0, tmp1_0, zero_const_vec)]})
                body_instrs.append({"flow": [("vselect", tmp3_0, tmp1_0, one_const_vec, two_const_vec)]})
                body_instrs.append({"valu": [("+", tmp_idx_0, tmp4_0, tmp3_0)]})
                body_instrs.append({"valu": [("<", tmp1_0, tmp_idx_0, n_nodes_vec)]})
                body_instrs.append({"flow": [("vselect", tmp_idx_0, tmp1_0, tmp_idx_0, zero_const_vec)]})
                body_instrs.append(
                    {
                        "store": [
                            ("vstore", tmp_addr_0, tmp_idx_0),
                            ("vstore", tmp_addr2_0, tmp_val_0),
                        ]
                    }
                )

        self.instrs.extend(body_instrs)
        self.instrs.append({"flow": [("pause",)]})

BASELINE = 147734

def do_kernel_test(
    forest_height: int,
    rounds: int,
    batch_size: int,
    seed: int = 123,
    trace: bool = False,
    prints: bool = False,
):
    print(f"{forest_height=}, {rounds=}, {batch_size=}")
    random.seed(seed)
    forest = Tree.generate(forest_height)
    inp = Input.generate(forest, batch_size, rounds)
    mem = build_mem_image(forest, inp)

    kb = KernelBuilder()
    kb.build_kernel(forest.height, len(forest.values), len(inp.indices), rounds)
    # print(kb.instrs)

    value_trace = {}
    machine = Machine(
        mem,
        kb.instrs,
        kb.debug_info(),
        n_cores=N_CORES,
        value_trace=value_trace,
        trace=trace,
    )
    machine.prints = prints
    for i, ref_mem in enumerate(reference_kernel2(mem, value_trace)):
        machine.run()
        inp_values_p = ref_mem[6]
        if prints:
            print(machine.mem[inp_values_p : inp_values_p + len(inp.values)])
            print(ref_mem[inp_values_p : inp_values_p + len(inp.values)])
        assert (
            machine.mem[inp_values_p : inp_values_p + len(inp.values)]
            == ref_mem[inp_values_p : inp_values_p + len(inp.values)]
        ), f"Incorrect result on round {i}"
        inp_indices_p = ref_mem[5]
        if prints:
            print(machine.mem[inp_indices_p : inp_indices_p + len(inp.indices)])
            print(ref_mem[inp_indices_p : inp_indices_p + len(inp.indices)])
        # Updating these in memory isn't required, but you can enable this check for debugging
        # assert machine.mem[inp_indices_p:inp_indices_p+len(inp.indices)] == ref_mem[inp_indices_p:inp_indices_p+len(inp.indices)]

    print("CYCLES: ", machine.cycle)
    print("Speedup over baseline: ", BASELINE / machine.cycle)
    return machine.cycle


class Tests(unittest.TestCase):
    def test_ref_kernels(self):
        """
        Test the reference kernels against each other
        """
        random.seed(123)
        for i in range(10):
            f = Tree.generate(4)
            inp = Input.generate(f, 10, 6)
            mem = build_mem_image(f, inp)
            reference_kernel(f, inp)
            for _ in reference_kernel2(mem, {}):
                pass
            assert inp.indices == mem[mem[5] : mem[5] + len(inp.indices)]
            assert inp.values == mem[mem[6] : mem[6] + len(inp.values)]

    def test_kernel_trace(self):
        # Full-scale example for performance testing
        do_kernel_test(10, 16, 256, trace=True, prints=False)

    # Passing this test is not required for submission, see submission_tests.py for the actual correctness test
    # You can uncomment this if you think it might help you debug
    # def test_kernel_correctness(self):
    #     for batch in range(1, 3):
    #         for forest_height in range(3):
    #             do_kernel_test(
    #                 forest_height + 2, forest_height + 4, batch * 16 * VLEN * N_CORES
    #             )

    def test_kernel_cycles(self):
        do_kernel_test(10, 16, 256)


# To run all the tests:
#    python perf_takehome.py
# To run a specific test:
#    python perf_takehome.py Tests.test_kernel_cycles
# To view a hot-reloading trace of all the instructions:  **Recommended debug loop**
# NOTE: The trace hot-reloading only works in Chrome. In the worst case if things aren't working, drag trace.json onto https://ui.perfetto.dev/
#    python perf_takehome.py Tests.test_kernel_trace
# Then run `python watch_trace.py` in another tab, it'll open a browser tab, then click "Open Perfetto"
# You can then keep that open and re-run the test to see a new trace.

# To run the proper checks to see which thresholds you pass:
#    python tests/submission_tests.py

if __name__ == "__main__":
    unittest.main()
