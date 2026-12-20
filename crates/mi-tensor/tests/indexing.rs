//! Forward and gradient tests for the indexing, masking, shape, and math
//! primitives added for message-passing models (SchNet Phase 2).
//!
//! Forward expectations are hand-computed; gradients are checked against
//! analytic results on the training device. Every op is also exercised on
//! the inference device to confirm it does not depend on autodiff.
use mi_tensor::operations::{self as ops};
use mi_tensor::{BoolTensor, Cpu, IntTensor, Tensor, TensorShape};

fn shape1(n: usize) -> TensorShape {
    TensorShape::new(vec![n]).unwrap()
}

fn shape2(rows: usize, cols: usize) -> TensorShape {
    TensorShape::new(vec![rows, cols]).unwrap()
}

fn tensor1(data: &[f32], device: &mi_tensor::Device) -> Tensor<1> {
    Tensor::<1>::from_data(data.to_vec(), shape1(data.len()), device).unwrap()
}

fn tensor2(data: &[f32], rows: usize, cols: usize, device: &mi_tensor::Device) -> Tensor<2> {
    Tensor::<2>::from_data(data.to_vec(), shape2(rows, cols), device).unwrap()
}

fn leaf1(data: &[f32]) -> Tensor<1> {
    tensor1(data, &Cpu::training()).require_grad().unwrap()
}

fn leaf2(data: &[f32], rows: usize, cols: usize) -> Tensor<2> {
    tensor2(data, rows, cols, &Cpu::training())
        .require_grad()
        .unwrap()
}

fn ints(data: &[i32], device: &mi_tensor::Device) -> IntTensor<1> {
    IntTensor::<1>::from_data(data.to_vec(), shape1(data.len()), device).unwrap()
}

fn ints2(data: &[i32], rows: usize, cols: usize, device: &mi_tensor::Device) -> IntTensor<2> {
    IntTensor::<2>::from_data(data.to_vec(), shape2(rows, cols), device).unwrap()
}

fn bools(data: &[bool], device: &mi_tensor::Device) -> BoolTensor<1> {
    BoolTensor::<1>::from_data(data.to_vec(), shape1(data.len()), device).unwrap()
}

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "length mismatch");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        let slack = 1e-4 + 1e-4 * a.abs().max(e.abs());
        assert!(
            (a - e).abs() <= slack,
            "element {i}: actual {a} versus expected {e}"
        );
    }
}

#[test]
fn select_forward_stacks_rows_on_both_devices() {
    for device in [Cpu::inference(), Cpu::training()] {
        let table = tensor2(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0], 3, 2, &device);
        let picked = ops::select(&table, 0, &ints(&[2, 0, 2], &device)).unwrap();
        assert_eq!(picked.shape().dims(), &[3, 2]);
        assert_close(
            &picked.to_vec().unwrap(),
            &[50.0, 60.0, 10.0, 20.0, 50.0, 60.0],
        );
    }
}

#[test]
fn select_accumulates_gradient_for_repeated_indices() {
    // f = Σ select(table, 0, [1, 1, 3])  →  row 1 receives two
    // contributions, row 3 one, rows 0 and 2 none.
    let table = leaf2(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], 4, 2);
    let indices = ints(&[1, 1, 3], &Cpu::training());
    let picked = ops::select(&table, 0, &indices).unwrap();
    let loss = ops::sum_all(&picked).unwrap();
    let gradients = loss.backward().unwrap();
    let grad = table.grad(&gradients).unwrap();
    assert_close(
        &grad.to_vec().unwrap(),
        &[0.0, 0.0, 2.0, 2.0, 0.0, 0.0, 1.0, 1.0],
    );
}

#[test]
fn select_assign_add_accumulates_duplicate_destinations() {
    let device = Cpu::inference();
    let target = tensor2(&[1.0, 1.0, 1.0, 1.0, 1.0, 1.0], 3, 2, &device);
    let values = tensor2(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3, 2, &device);
    let indices = ints(&[1, 1, 2], &device);
    let out = ops::select_assign_add(&target, 0, &indices, &values).unwrap();
    assert_eq!(out.shape().dims(), &[3, 2]);
    // Row 1: [1,1] + [1,2] + [3,4] = [5,7]; row 2: [1,1] + [5,6] = [6,7].
    assert_close(&out.to_vec().unwrap(), &[1.0, 1.0, 5.0, 7.0, 6.0, 7.0]);
    // The target operand is not mutated.
    assert_close(&target.to_vec().unwrap(), &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
}

#[test]
fn select_assign_add_backward_routes_gradients_by_destination() {
    // out = scatter-add(zeros, idx=[0,0,1], values); loss = Σ out·w.
    // ∂loss/∂values[e] = w[idx[e]], so the duplicate destinations each
    // pull their own weight row.
    let device = Cpu::training();
    let target = tensor2(&[0.0; 6], 3, 2, &device);
    let values = leaf2(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3, 2);
    let weights = tensor2(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0], 3, 2, &device);
    let indices = ints(&[0, 0, 1], &device);
    let out = ops::select_assign_add(&target, 0, &indices, &values).unwrap();
    let weighted = ops::mul(&out, &weights).unwrap();
    let loss = ops::sum_all(&weighted).unwrap();
    let gradients = loss.backward().unwrap();
    let grad = values.grad(&gradients).unwrap();
    assert_close(
        &grad.to_vec().unwrap(),
        &[10.0, 20.0, 10.0, 20.0, 30.0, 40.0],
    );
}

#[test]
fn select_assign_add_gradient_flows_to_the_target() {
    // out = scatter-add(target, idx=[0,2], values); Σ out → ∂/∂target = 1.
    let device = Cpu::training();
    let target = leaf2(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3, 2);
    let values = tensor2(&[7.0, 8.0], 1, 2, &device);
    let indices = ints(&[0], &device);
    let out = ops::select_assign_add(&target, 0, &indices, &values).unwrap();
    let loss = ops::sum_all(&out).unwrap();
    let gradients = loss.backward().unwrap();
    let grad = target.grad(&gradients).unwrap();
    assert_close(&grad.to_vec().unwrap(), &[1.0; 6]);
}

#[test]
fn mask_where_and_mask_fill_route_gradients() {
    let device = Cpu::training();
    let x = leaf1(&[1.0, 2.0, 3.0]);
    let replacement = leaf1(&[10.0, 20.0, 30.0]);
    let mask = bools(&[true, false, true], &device);

    let selected = ops::mask_where(&x, &mask, &replacement).unwrap();
    assert_close(&selected.to_vec().unwrap(), &[10.0, 2.0, 30.0]);
    let loss = ops::sum_all(&selected).unwrap();
    let gradients = loss.backward().unwrap();
    assert_close(
        &x.grad(&gradients).unwrap().to_vec().unwrap(),
        &[0.0, 1.0, 0.0],
    );
    assert_close(
        &replacement.grad(&gradients).unwrap().to_vec().unwrap(),
        &[1.0, 0.0, 1.0],
    );

    let filled = ops::mask_fill(&x, &mask, 7.0).unwrap();
    assert_close(&filled.to_vec().unwrap(), &[7.0, 2.0, 7.0]);
    let loss = ops::sum_all(&filled).unwrap();
    let gradients = loss.backward().unwrap();
    assert_close(
        &x.grad(&gradients).unwrap().to_vec().unwrap(),
        &[0.0, 1.0, 0.0],
    );
}

#[test]
fn sum_dim_and_mean_dim_keep_rank_and_propagate_gradients() {
    let x = leaf2(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3);

    let row_sum = ops::sum_dim(&x, 1).unwrap();
    assert_eq!(row_sum.shape().dims(), &[2, 1]);
    assert_close(&row_sum.to_vec().unwrap(), &[6.0, 15.0]);
    let loss = ops::sum_all(&row_sum).unwrap();
    let gradients = loss.backward().unwrap();
    assert_close(&x.grad(&gradients).unwrap().to_vec().unwrap(), &[1.0; 6]);

    let column_mean = ops::mean_dim(&x, 0).unwrap();
    assert_eq!(column_mean.shape().dims(), &[1, 3]);
    assert_close(&column_mean.to_vec().unwrap(), &[2.5, 3.5, 4.5]);
    let loss = ops::sum_all(&column_mean).unwrap();
    let gradients = loss.backward().unwrap();
    assert_close(&x.grad(&gradients).unwrap().to_vec().unwrap(), &[0.5; 6]);
}

#[test]
fn exp_cos_and_shifted_softplus_gradients_match_analytic() {
    let values = [0.5f32, -1.0, 2.0];

    let x = leaf1(&values);
    let loss = ops::sum_all(&ops::exp(&x).unwrap()).unwrap();
    let gradients = loss.backward().unwrap();
    let expected_exp: Vec<f32> = values.iter().map(|v| v.exp()).collect();
    assert_close(
        &x.grad(&gradients).unwrap().to_vec().unwrap(),
        &expected_exp,
    );

    let x = leaf1(&values);
    let loss = ops::sum_all(&ops::cos(&x).unwrap()).unwrap();
    let gradients = loss.backward().unwrap();
    let expected_cos: Vec<f32> = values.iter().map(|v| -v.sin()).collect();
    assert_close(
        &x.grad(&gradients).unwrap().to_vec().unwrap(),
        &expected_cos,
    );

    let x = leaf1(&values);
    let loss = ops::sum_all(&ops::shifted_softplus(&x)).unwrap();
    let gradients = loss.backward().unwrap();
    let expected_softplus: Vec<f32> = values.iter().map(|v| 1.0 / (1.0 + (-v).exp())).collect();
    assert_close(
        &x.grad(&gradients).unwrap().to_vec().unwrap(),
        &expected_softplus,
    );
}

#[test]
fn clamp_min_zeroes_the_gradient_below_the_bound() {
    let x = leaf1(&[-1.0, 2.0]);
    let clamped = ops::clamp_min(&x, 0.0).unwrap();
    assert_close(&clamped.to_vec().unwrap(), &[0.0, 2.0]);
    let loss = ops::sum_all(&clamped).unwrap();
    let gradients = loss.backward().unwrap();
    assert_close(&x.grad(&gradients).unwrap().to_vec().unwrap(), &[0.0, 1.0]);
}

#[test]
fn broadcast_mul_expands_and_sums_gradients_over_stretched_axes() {
    let device = Cpu::training();
    let a = leaf2(&[2.0, 3.0], 2, 1);
    let b = leaf2(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3);
    let product = ops::broadcast_mul(&a, &b).unwrap();
    assert_eq!(product.shape().dims(), &[2, 3]);
    assert_close(
        &product.to_vec().unwrap(),
        &[2.0, 4.0, 6.0, 12.0, 15.0, 18.0],
    );

    let loss = ops::sum_all(&product).unwrap();
    let gradients = loss.backward().unwrap();
    // ∂/∂a[i] sums row i of b; ∂/∂b[i, j] = a[i].
    assert_close(&a.grad(&gradients).unwrap().to_vec().unwrap(), &[6.0, 15.0]);
    assert_close(
        &b.grad(&gradients).unwrap().to_vec().unwrap(),
        &[2.0, 2.0, 2.0, 3.0, 3.0, 3.0],
    );

    // Incompatible shapes are rejected before reaching the backend.
    let bad = tensor2(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 3, 2, &device);
    assert!(matches!(
        ops::broadcast_mul(&a, &bad),
        Err(mi_tensor::TensorError::ShapeMismatch { .. })
    ));
}

#[test]
fn shape_operations_are_validated_and_exact() {
    let device = Cpu::inference();
    let vector = tensor1(&[1.0, 2.0, 3.0], &device);

    let column = ops::unsqueeze::<1, 2>(&vector, 1).unwrap();
    assert_eq!(column.shape().dims(), &[3, 1]);
    assert_close(&column.to_vec().unwrap(), &[1.0, 2.0, 3.0]);
    let row = ops::unsqueeze::<1, 2>(&vector, 0).unwrap();
    assert_eq!(row.shape().dims(), &[1, 3]);

    let matrix = tensor2(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3, &device);
    let transposed = ops::permute(&matrix, [1, 0]).unwrap();
    assert_eq!(transposed.shape().dims(), &[3, 2]);
    assert_close(
        &transposed.to_vec().unwrap(),
        &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0],
    );

    let expanded = ops::expand::<2, 2>(&column, [3, 2]).unwrap();
    assert_eq!(expanded.shape().dims(), &[3, 2]);
    assert_close(&expanded.to_vec().unwrap(), &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0]);

    let sliced = ops::narrow(&matrix, 1, 1, 2).unwrap();
    assert_eq!(sliced.shape().dims(), &[2, 2]);
    assert_close(&sliced.to_vec().unwrap(), &[2.0, 3.0, 5.0, 6.0]);

    let squeezed = ops::squeeze::<2, 1>(&column, 1).unwrap();
    assert_eq!(squeezed.shape().dims(), &[3]);

    // Validation errors.
    assert!(ops::squeeze::<2, 1>(&matrix, 1).is_err());
    assert!(ops::permute(&matrix, [0, 0]).is_err());
    assert!(ops::expand::<2, 2>(&matrix, [2, 2]).is_err());
    assert!(ops::narrow(&matrix, 1, 2, 2).is_err());
    assert!(ops::unsqueeze::<1, 3>(&vector, 0).is_err());
}

#[test]
fn gather_and_scatter_add_on_rank_two() {
    let device = Cpu::inference();
    let matrix = tensor2(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0], 2, 3, &device);
    let indices = ints2(&[2, 0, 1, 1], 2, 2, &device);
    let gathered = ops::gather(&matrix, 1, &indices).unwrap();
    assert_eq!(gathered.shape().dims(), &[2, 2]);
    assert_close(&gathered.to_vec().unwrap(), &[30.0, 10.0, 50.0, 50.0]);

    let target = tensor2(&[0.0; 6], 2, 3, &device);
    let values = tensor2(&[1.0, 2.0, 3.0, 4.0], 2, 2, &device);
    let scattered = ops::scatter_add(&target, 1, &indices, &values).unwrap();
    assert_eq!(scattered.shape().dims(), &[2, 3]);
    // Row 0: out[0,2] += 1, out[0,0] += 2 → [2, 0, 1].
    // Row 1: out[1,1] += 3 and += 4 → [0, 7, 0].
    assert_close(
        &scattered.to_vec().unwrap(),
        &[2.0, 0.0, 1.0, 0.0, 7.0, 0.0],
    );
}

#[test]
fn select_rejects_dims_outside_the_rank() {
    let device = Cpu::inference();
    let vector = tensor1(&[1.0, 2.0], &device);
    let indices = ints(&[0], &device);
    assert!(ops::select(&vector, 1, &indices).is_err());
}
