use super::{
    columns::{MemoryLocalCols, NUM_MEMORY_LOCAL_INIT_COLS},
    MemoryLocalChip,
};
use crate::machine::{
    builder::ChipBuilder,
    lookup::{LookupScope, LookupType, SymbolicLookup},
};
use p3_air::{Air, BaseAir};
use p3_field::{Field, FieldAlgebra};
use p3_matrix::Matrix;
use std::borrow::Borrow;

impl<F: Field> BaseAir<F> for MemoryLocalChip<F> {
    fn width(&self) -> usize {
        NUM_MEMORY_LOCAL_INIT_COLS
    }
}

impl<F: Field, CB: ChipBuilder<F>> Air<CB> for MemoryLocalChip<F>
where
    CB::Var: Sized,
{
    fn eval(&self, builder: &mut CB) {
        let main = builder.main();
        let local = main.row_slice(0);
        let local: &MemoryLocalCols<CB::Var> = (*local).borrow();

        for local in local.memory_local_entries.iter() {
            builder.assert_eq(
                local.is_real * local.is_real * local.is_real,
                local.is_real * local.is_real * local.is_real,
            );

            let mut values = vec![
                local.initial_chunk.into(),
                local.initial_clk.into(),
                local.addr.into(),
            ];
            values.extend(local.initial_value.map(Into::into));
            // Looked initial values and looking final values for Regional scope.
            builder.looked(SymbolicLookup::new(
                values,
                local.is_real.into(),
                LookupType::Memory,
                LookupScope::Regional,
            ));

            // Send the "receive interaction" to the global table.
            builder.looking(SymbolicLookup::new(
                vec![
                    local.initial_chunk.into(),
                    local.initial_clk.into(),
                    local.addr.into(),
                    local.initial_value[0].into(),
                    local.initial_value[1].into(),
                    local.initial_value[2].into(),
                    local.initial_value[3].into(),
                    CB::Expr::ZERO,
                    CB::Expr::ONE,
                    CB::Expr::from_canonical_u8(LookupType::Memory as u8),
                ],
                local.is_real.into(),
                LookupType::Global,
                LookupScope::Regional,
            ));

            // Send the "send interaction" to the global table.
            builder.looking(SymbolicLookup::new(
                vec![
                    local.final_chunk.into(),
                    local.final_clk.into(),
                    local.addr.into(),
                    local.final_value[0].into(),
                    local.final_value[1].into(),
                    local.final_value[2].into(),
                    local.final_value[3].into(),
                    CB::Expr::ONE,
                    CB::Expr::ZERO,
                    CB::Expr::from_canonical_u8(LookupType::Memory as u8),
                ],
                local.is_real.into(),
                LookupType::Global,
                LookupScope::Regional,
            ));

            let mut values = vec![
                local.final_chunk.into(),
                local.final_clk.into(),
                local.addr.into(),
            ];
            values.extend(local.final_value.map(Into::into));
            builder.looking(SymbolicLookup::new(
                values,
                local.is_real.into(),
                LookupType::Memory,
                LookupScope::Regional,
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::MemoryLocalChip;
    use crate::machine::chip::ChipBehavior;
    use crate::machine::folder::SymbolicConstraintFolder;
    use p3_air::Air;
    use p3_air::AirBuilder;
    use p3_air::BaseAir;
    use p3_baby_bear::BabyBear;
    use p3_field::FieldAlgebra;
    use p3_matrix::Matrix;
    use p3_uni_stark::SymbolicExpression;

    /// PoC: `MemoryLocal` uses `is_real` as lookup multiplicity, but the AIR does not constrain
    /// `is_real` to be boolean. This test intentionally FAILS on the current implementation to
    /// expose the soundness issue.
    ///
    /// Run:
    /// `cargo test -p pico-vm poc_memory_local_is_real_not_boolean_constrained -- --nocapture`
    #[test]
    fn poc_memory_local_is_real_not_boolean_constrained() {
        let chip = MemoryLocalChip::<BabyBear>::default();

        // Build a symbolic AIR builder so we can inspect the exact constraint AST.
        let mut builder =
            SymbolicConstraintFolder::<BabyBear>::new(chip.preprocessed_width(), chip.width());

        // Grab the `is_real` variable (first entry in the packed row) so we can search for a
        // boolean constraint specifically on it.
        let (is_real_entry, is_real_index) = {
            use crate::chips::chips::riscv_memory::local::columns::MemoryLocalCols;
            use std::borrow::Borrow;

            let main = builder.main();
            let local = main.row_slice(0);
            let local: &MemoryLocalCols<_> = (*local).borrow();
            let v = local.memory_local_entries[0].is_real;
            (v.entry, v.index)
        };

        chip.eval(&mut builder);
        let constraints = builder.constraints();

        // Sanity: the chip does emit lookups, and their multiplicities depend on `is_real`.
        let (looking, looked) = {
            let mut builder =
                SymbolicConstraintFolder::<BabyBear>::new(chip.preprocessed_width(), chip.width());
            chip.eval(&mut builder);
            builder.lookups()
        };
        assert!(
            !looking.is_empty() || !looked.is_empty(),
            "expected MemoryLocal to emit lookups; otherwise this PoC is not meaningful"
        );

        // Helper predicates over the symbolic AST.
        fn is_var<F: Copy>(
            e: &SymbolicExpression<F>,
            entry: p3_uni_stark::Entry,
            index: usize,
        ) -> bool {
            matches!(e, SymbolicExpression::Variable(v) if v.entry == entry && v.index == index)
        }

        fn is_const<F: Copy + PartialEq>(e: &SymbolicExpression<F>, c: F) -> bool {
            matches!(e, SymbolicExpression::Constant(x) if *x == c)
        }

        fn is_var_minus_one<F: Copy + PartialEq>(
            e: &SymbolicExpression<F>,
            entry: p3_uni_stark::Entry,
            index: usize,
            one: F,
        ) -> bool {
            match e {
                SymbolicExpression::Sub { x, y, .. } => is_var(x, entry, index) && is_const(y, one),
                _ => false,
            }
        }

        // Detect the canonical `assert_bool(is_real)` pattern: `is_real * (is_real - 1) = 0`.
        let has_is_real_bool_constraint = constraints.iter().any(|c| match c {
            SymbolicExpression::Mul { x, y, .. } => {
                (is_var(x, is_real_entry, is_real_index)
                    && is_var_minus_one(y, is_real_entry, is_real_index, BabyBear::ONE))
                    || (is_var(y, is_real_entry, is_real_index)
                        && is_var_minus_one(x, is_real_entry, is_real_index, BabyBear::ONE))
            }
            _ => false,
        });

        assert!(
            has_is_real_bool_constraint,
            "PoC triggered: `MemoryLocal` does not boolean-constrain `is_real` (missing `is_real*(is_real-1)=0`), \
             yet `is_real` is used as lookup multiplicity"
        );
    }
}
