// ACAB-X High-Performance CPU Kernels
// Written in Rust with no external dependencies for zero-friction compilation.
// Exposes extern "C" FFI boundaries for ctypes integration.

const MAX_BLOCK_SIZE: usize = 1_048_576;
const MAX_TENSOR_ELEMENTS: usize = 16_777_216;

fn checked_layout(
    size: usize,
    block_size: usize,
    packing_divisor: usize,
) -> Option<(usize, usize)> {
    if size == 0
        || block_size == 0
        || size > MAX_TENSOR_ELEMENTS
        || block_size > MAX_BLOCK_SIZE
        || (packing_divisor > 1 && block_size % packing_divisor != 0)
    {
        return None;
    }
    let num_blocks = 1 + (size - 1) / block_size;
    let padded_elements = num_blocks.checked_mul(block_size)?;
    if padded_elements > MAX_TENSOR_ELEMENTS {
        return None;
    }
    Some((num_blocks, padded_elements))
}

fn is_aligned<T>(ptr: *const T) -> bool {
    (ptr as usize) % std::mem::align_of::<T>() == 0
}

// AVX-512 / AVX2 intrinsics available for future SIMD kernels
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[allow(unused_imports)]
pub(crate) use std::arch::x86_64::*;

#[unsafe(no_mangle)]
pub extern "C" fn quantize_binary(
    input_ptr: *const f32,
    output_data_ptr: *mut u8,
    output_scales_ptr: *mut f32,
    size: usize,
    block_size: usize,
) -> i32 {
    let Some((num_blocks, _)) = checked_layout(size, block_size, 8) else {
        return -1;
    };
    if input_ptr.is_null()
        || output_data_ptr.is_null()
        || output_scales_ptr.is_null()
        || !is_aligned(input_ptr)
        || !is_aligned(output_scales_ptr)
    {
        return -1;
    }
    let input = unsafe { std::slice::from_raw_parts(input_ptr, size) };
    if input.iter().any(|value| !value.is_finite()) {
        return -1;
    }
    let output_data =
        unsafe { std::slice::from_raw_parts_mut(output_data_ptr, num_blocks * (block_size / 8)) };
    let output_scales = unsafe { std::slice::from_raw_parts_mut(output_scales_ptr, num_blocks) };

    for b in 0..num_blocks {
        let start = b * block_size;
        let end = std::cmp::min(start + block_size, size);
        let block = &input[start..end];

        // 1. Calculate scale: mean of absolute values
        // Accumulate in f64 so a valid finite float32 block cannot overflow
        // its scale sum before division by the block size.
        let mut sum_abs = 0.0f64;
        for &val in block {
            sum_abs += f64::from(val.abs());
        }
        let scale = if block.is_empty() {
            0.0
        } else {
            // Match the Python reference: the final partial block is zero-padded
            // before its mean absolute scale is calculated.
            (sum_abs / block_size as f64) as f32
        };
        output_scales[b] = scale;

        // 2. Pack 1-bit values (sign of the float: 1 if >= 0, 0 if < 0)
        let byte_count = block_size / 8;
        let data_start = b * byte_count;
        for i in 0..byte_count {
            let mut packed_byte = 0u8;
            for bit in 0..8 {
                let idx = i * 8 + bit;
                if idx < block.len() {
                    if block[idx] >= 0.0 {
                        packed_byte |= 1 << bit;
                    }
                }
            }
            output_data[data_start + i] = packed_byte;
        }
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn dequantize_binary(
    data_ptr: *const u8,
    scales_ptr: *const f32,
    output_ptr: *mut f32,
    size: usize,
    block_size: usize,
) -> i32 {
    let Some((num_blocks, _)) = checked_layout(size, block_size, 8) else {
        return -1;
    };
    if data_ptr.is_null()
        || scales_ptr.is_null()
        || output_ptr.is_null()
        || !is_aligned(scales_ptr)
        || !is_aligned(output_ptr)
    {
        return -1;
    }
    let byte_count_per_block = block_size / 8;
    let Some(data_len) = num_blocks.checked_mul(byte_count_per_block) else {
        return -1;
    };
    let data = unsafe { std::slice::from_raw_parts(data_ptr, data_len) };
    let scales = unsafe { std::slice::from_raw_parts(scales_ptr, num_blocks) };
    if scales
        .iter()
        .any(|scale| !scale.is_finite() || *scale < 0.0)
    {
        return -1;
    }
    let output = unsafe { std::slice::from_raw_parts_mut(output_ptr, size) };

    for b in 0..num_blocks {
        let scale = scales[b];
        let start = b * block_size;
        let data_start = b * byte_count_per_block;

        for i in 0..byte_count_per_block {
            let packed_byte = data[data_start + i];
            for bit in 0..8 {
                let idx = start + i * 8 + bit;
                if idx < size {
                    let sign = if (packed_byte & (1 << bit)) != 0 {
                        1.0f32
                    } else {
                        -1.0f32
                    };
                    output[idx] = sign * scale;
                }
            }
        }
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn quantize_ternary(
    input_ptr: *const f32,
    output_data_ptr: *mut u8,
    output_scales_ptr: *mut f32,
    size: usize,
    block_size: usize,
) -> i32 {
    // Ternary values (-1, 0, 1) packed 5 per byte (3^5 = 243 fits in u8)
    let Some((num_blocks, _)) = checked_layout(size, block_size, 1) else {
        return -1;
    };
    if input_ptr.is_null()
        || output_data_ptr.is_null()
        || output_scales_ptr.is_null()
        || !is_aligned(input_ptr)
        || !is_aligned(output_scales_ptr)
    {
        return -1;
    }
    let input = unsafe { std::slice::from_raw_parts(input_ptr, size) };
    if input.iter().any(|value| !value.is_finite()) {
        return -1;
    }
    let bytes_per_block = 1 + (block_size - 1) / 5;
    let Some(data_len) = num_blocks.checked_mul(bytes_per_block) else {
        return -1;
    };
    let output_data = unsafe { std::slice::from_raw_parts_mut(output_data_ptr, data_len) };
    let output_scales = unsafe { std::slice::from_raw_parts_mut(output_scales_ptr, num_blocks) };

    for b in 0..num_blocks {
        let start = b * block_size;
        let end = std::cmp::min(start + block_size, size);
        let block = &input[start..end];

        // 1. Calculate scale: max absolute value * 0.7 (standard heuristic for ternary quantization)
        let mut max_abs = 0.0f32;
        for &val in block {
            let abs_val = val.abs();
            if abs_val > max_abs {
                max_abs = abs_val;
            }
        }
        let threshold = max_abs * 0.5;
        let scale = max_abs;
        output_scales[b] = scale;

        // 2. Pack 5 ternary values per byte
        let data_start = b * bytes_per_block;
        for i in 0..bytes_per_block {
            let mut val_byte = 0u8;
            let mut multiplier = 1u8;
            for element in 0..5 {
                let idx = i * 5 + element;
                let ternary_val = if idx < block.len() {
                    let v = block[idx];
                    if v > threshold {
                        2 // mapped to +1
                    } else if v < -threshold {
                        0 // mapped to -1
                    } else {
                        1 // mapped to 0
                    }
                } else {
                    1 // padding default is 0 (mapped to 1)
                };
                val_byte += ternary_val * multiplier;
                multiplier *= 3;
            }
            output_data[data_start + i] = val_byte;
        }
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn dequantize_ternary(
    data_ptr: *const u8,
    scales_ptr: *const f32,
    output_ptr: *mut f32,
    size: usize,
    block_size: usize,
) -> i32 {
    let Some((num_blocks, _)) = checked_layout(size, block_size, 1) else {
        return -1;
    };
    if data_ptr.is_null()
        || scales_ptr.is_null()
        || output_ptr.is_null()
        || !is_aligned(scales_ptr)
        || !is_aligned(output_ptr)
    {
        return -1;
    }
    let bytes_per_block = 1 + (block_size - 1) / 5;
    let Some(data_len) = num_blocks.checked_mul(bytes_per_block) else {
        return -1;
    };
    let data = unsafe { std::slice::from_raw_parts(data_ptr, data_len) };
    let scales = unsafe { std::slice::from_raw_parts(scales_ptr, num_blocks) };
    if scales
        .iter()
        .any(|scale| !scale.is_finite() || *scale < 0.0)
    {
        return -1;
    }
    if data.iter().any(|byte| *byte > 242) {
        return -1;
    }
    let output = unsafe { std::slice::from_raw_parts_mut(output_ptr, size) };

    for b in 0..num_blocks {
        let scale = scales[b];
        let start = b * block_size;
        let data_start = b * bytes_per_block;

        for i in 0..bytes_per_block {
            let mut val_byte = data[data_start + i];
            for element in 0..5 {
                let idx = start + i * 5 + element;
                if idx < size {
                    let digit = val_byte % 3;
                    val_byte /= 3;
                    let ternary_val = match digit {
                        0 => -1.0f32,
                        1 => 0.0f32,
                        2 => 1.0f32,
                        _ => 0.0f32,
                    };
                    output[idx] = ternary_val * scale;
                }
            }
        }
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn quantize_int4(
    input_ptr: *const f32,
    output_data_ptr: *mut u8,
    output_scales_ptr: *mut f32,
    size: usize,
    block_size: usize,
) -> i32 {
    let Some((num_blocks, _)) = checked_layout(size, block_size, 2) else {
        return -1;
    };
    if input_ptr.is_null()
        || output_data_ptr.is_null()
        || output_scales_ptr.is_null()
        || !is_aligned(input_ptr)
        || !is_aligned(output_scales_ptr)
    {
        return -1;
    }
    let input = unsafe { std::slice::from_raw_parts(input_ptr, size) };
    if input.iter().any(|value| !value.is_finite()) {
        return -1;
    }
    let bytes_per_block = block_size / 2;
    let Some(data_len) = num_blocks.checked_mul(bytes_per_block) else {
        return -1;
    };
    let output_data = unsafe { std::slice::from_raw_parts_mut(output_data_ptr, data_len) };
    let output_scales = unsafe { std::slice::from_raw_parts_mut(output_scales_ptr, num_blocks) };

    for b in 0..num_blocks {
        let start = b * block_size;
        let end = std::cmp::min(start + block_size, size);
        let block = &input[start..end];

        let mut max_abs = 0.0f32;
        for &val in block {
            let abs_val = val.abs();
            if abs_val > max_abs {
                max_abs = abs_val;
            }
        }
        let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 7.0 };
        output_scales[b] = scale;

        let data_start = b * bytes_per_block;
        for i in 0..bytes_per_block {
            let idx1 = i * 2;
            let idx2 = i * 2 + 1;

            let val1 = if idx1 < block.len() {
                ((block[idx1] / scale).round_ties_even() as i32).clamp(-8, 7)
            } else {
                0
            };
            let val2 = if idx2 < block.len() {
                ((block[idx2] / scale).round_ties_even() as i32).clamp(-8, 7)
            } else {
                0
            };

            // Map [-8, 7] to [0, 15] for unsigned storage
            let uval1 = (val1 + 8) as u8;
            let uval2 = (val2 + 8) as u8;

            output_data[data_start + i] = uval1 | (uval2 << 4);
        }
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn dequantize_int4(
    data_ptr: *const u8,
    scales_ptr: *const f32,
    output_ptr: *mut f32,
    size: usize,
    block_size: usize,
) -> i32 {
    let Some((num_blocks, _)) = checked_layout(size, block_size, 2) else {
        return -1;
    };
    if data_ptr.is_null()
        || scales_ptr.is_null()
        || output_ptr.is_null()
        || !is_aligned(scales_ptr)
        || !is_aligned(output_ptr)
    {
        return -1;
    }
    let bytes_per_block = block_size / 2;
    let Some(data_len) = num_blocks.checked_mul(bytes_per_block) else {
        return -1;
    };
    let data = unsafe { std::slice::from_raw_parts(data_ptr, data_len) };
    let scales = unsafe { std::slice::from_raw_parts(scales_ptr, num_blocks) };
    if scales
        .iter()
        .any(|scale| !scale.is_finite() || *scale < 0.0)
    {
        return -1;
    }
    let output = unsafe { std::slice::from_raw_parts_mut(output_ptr, size) };

    for b in 0..num_blocks {
        let scale = scales[b];
        let start = b * block_size;
        let data_start = b * bytes_per_block;

        for i in 0..bytes_per_block {
            let packed_byte = data[data_start + i];

            let uval1 = packed_byte & 0x0F;
            let uval2 = (packed_byte >> 4) & 0x0F;

            let val1 = (uval1 as i32) - 8;
            let val2 = (uval2 as i32) - 8;

            let idx1 = start + i * 2;
            let idx2 = start + i * 2 + 1;

            if idx1 < size {
                output[idx1] = (val1 as f32) * scale;
            }
            if idx2 < size {
                output[idx2] = (val2 as f32) * scale;
            }
        }
    }
    0
}

#[cfg(test)]
mod ffi_boundary_tests {
    use super::*;

    #[test]
    fn exported_kernels_reject_invalid_sizes_before_slice_construction() {
        let input = [0.0f32; 1];
        let mut data = [0u8; 8];
        let scales = [1.0f32; 1];
        let mut output = [0.0f32; 8];
        let mut output_scales = [0.0f32; 1];

        assert_eq!(
            quantize_binary(
                input.as_ptr(),
                data.as_mut_ptr(),
                output_scales.as_mut_ptr(),
                usize::MAX,
                8
            ),
            -1
        );
        assert_eq!(
            quantize_binary(
                input.as_ptr(),
                data.as_mut_ptr(),
                output_scales.as_mut_ptr(),
                1,
                7
            ),
            -1
        );
        assert_eq!(
            dequantize_binary(
                data.as_ptr(),
                scales.as_ptr(),
                output.as_mut_ptr(),
                usize::MAX,
                8
            ),
            -1
        );
        assert_eq!(
            quantize_ternary(
                input.as_ptr(),
                data.as_mut_ptr(),
                output_scales.as_mut_ptr(),
                usize::MAX,
                5
            ),
            -1
        );
        assert_eq!(
            dequantize_ternary(
                data.as_ptr(),
                scales.as_ptr(),
                output.as_mut_ptr(),
                usize::MAX,
                5
            ),
            -1
        );
        assert_eq!(
            quantize_int4(
                input.as_ptr(),
                data.as_mut_ptr(),
                output_scales.as_mut_ptr(),
                1,
                3
            ),
            -1
        );
        assert_eq!(
            dequantize_int4(
                data.as_ptr(),
                scales.as_ptr(),
                output.as_mut_ptr(),
                usize::MAX,
                2
            ),
            -1
        );
    }
}

#[cfg(test)]
mod ffi_numeric_boundary_tests {
    use super::*;

    #[test]
    fn quantizers_reject_nonfinite_input_values() {
        let input = [f32::NAN];
        let mut data = [0u8; 8];
        let mut scales = [0.0f32; 1];
        assert_eq!(
            quantize_binary(input.as_ptr(), data.as_mut_ptr(), scales.as_mut_ptr(), 1, 8),
            -1
        );
        assert_eq!(
            quantize_ternary(input.as_ptr(), data.as_mut_ptr(), scales.as_mut_ptr(), 1, 8),
            -1
        );
        assert_eq!(
            quantize_int4(input.as_ptr(), data.as_mut_ptr(), scales.as_mut_ptr(), 1, 2),
            -1
        );
    }

    #[test]
    fn dequantizers_reject_nonfinite_or_negative_scales() {
        let data = [0u8; 8];
        let invalid_scales = [f32::INFINITY];
        let mut output = [0.0f32; 8];
        assert_eq!(
            dequantize_binary(
                data.as_ptr(),
                invalid_scales.as_ptr(),
                output.as_mut_ptr(),
                1,
                8
            ),
            -1
        );
        assert_eq!(
            dequantize_ternary(
                data.as_ptr(),
                invalid_scales.as_ptr(),
                output.as_mut_ptr(),
                1,
                5
            ),
            -1
        );
        assert_eq!(
            dequantize_int4(
                data.as_ptr(),
                invalid_scales.as_ptr(),
                output.as_mut_ptr(),
                1,
                2
            ),
            -1
        );
    }

    #[test]
    fn ternary_decoder_rejects_noncanonical_packed_bytes() {
        let data = [243u8];
        let scales = [1.0f32];
        let mut output = [0.0f32; 5];
        assert_eq!(
            dequantize_ternary(data.as_ptr(), scales.as_ptr(), output.as_mut_ptr(), 5, 5),
            -1
        );
    }
}

#[cfg(test)]
mod int4_rounding_parity_tests {
    use super::*;

    #[test]
    fn int4_uses_ties_to_even_rounding_like_pytorch() {
        let input = [7.0f32, 0.5, 1.5, -0.5, -1.5, 2.5, -2.5, 0.0];
        let mut packed = [0u8; 4];
        let mut scales = [0.0f32; 1];
        assert_eq!(
            quantize_int4(
                input.as_ptr(),
                packed.as_mut_ptr(),
                scales.as_mut_ptr(),
                input.len(),
                input.len(),
            ),
            0
        );
        assert_eq!(scales[0], 1.0);
        let expected = [0x8F, 0x8A, 0xA6, 0x86];
        assert_eq!(packed, expected);
    }
}

#[cfg(test)]
mod ffi_pointer_boundary_tests {
    use super::*;

    #[test]
    fn binary_kernels_reject_null_pointers_before_slice_construction() {
        let input = [0.0f32; 8];
        let mut packed = [0u8; 1];
        let mut scales = [1.0f32; 1];
        let mut output = [0.0f32; 8];

        assert_eq!(
            quantize_binary(
                std::ptr::null(),
                packed.as_mut_ptr(),
                scales.as_mut_ptr(),
                8,
                8,
            ),
            -1
        );
        assert_eq!(
            quantize_binary(
                input.as_ptr(),
                std::ptr::null_mut(),
                scales.as_mut_ptr(),
                8,
                8,
            ),
            -1
        );
        assert_eq!(
            quantize_binary(
                input.as_ptr(),
                packed.as_mut_ptr(),
                std::ptr::null_mut(),
                8,
                8,
            ),
            -1
        );
        assert_eq!(
            dequantize_binary(std::ptr::null(), scales.as_ptr(), output.as_mut_ptr(), 8, 8,),
            -1
        );
        assert_eq!(
            dequantize_binary(packed.as_ptr(), std::ptr::null(), output.as_mut_ptr(), 8, 8,),
            -1
        );
        assert_eq!(
            dequantize_binary(packed.as_ptr(), scales.as_ptr(), std::ptr::null_mut(), 8, 8,),
            -1
        );
    }

    #[test]
    fn binary_kernels_reject_misaligned_float_pointers() {
        let mut bytes = [0u8; 40];
        let misaligned_mut = unsafe { bytes.as_mut_ptr().add(1) as *mut f32 };
        let misaligned = misaligned_mut as *const f32;
        let mut packed = [0u8; 1];
        let mut scales = [1.0f32; 1];
        let mut output = [0.0f32; 8];
        let input = [0.0f32; 8];

        assert_eq!(
            quantize_binary(misaligned, packed.as_mut_ptr(), scales.as_mut_ptr(), 8, 8,),
            -1
        );
        assert_eq!(
            quantize_binary(input.as_ptr(), packed.as_mut_ptr(), misaligned_mut, 8, 8,),
            -1
        );
        assert_eq!(
            dequantize_binary(packed.as_ptr(), misaligned, output.as_mut_ptr(), 8, 8,),
            -1
        );
        assert_eq!(
            dequantize_binary(packed.as_ptr(), scales.as_ptr(), misaligned_mut, 8, 8,),
            -1
        );
    }
}

#[cfg(test)]
mod ffi_all_kernel_boundary_tests {
    use super::*;

    #[test]
    fn ternary_and_int4_kernels_reject_null_pointers_and_invalid_layouts() {
        let input = [0.0f32; 8];
        let mut packed = [0u8; 8];
        let mut scales = [1.0f32; 2];
        let mut output = [0.0f32; 8];

        assert_eq!(
            quantize_ternary(
                std::ptr::null(),
                packed.as_mut_ptr(),
                scales.as_mut_ptr(),
                8,
                8,
            ),
            -1
        );
        assert_eq!(
            quantize_ternary(
                input.as_ptr(),
                std::ptr::null_mut(),
                scales.as_mut_ptr(),
                8,
                8,
            ),
            -1
        );
        assert_eq!(
            quantize_ternary(
                input.as_ptr(),
                packed.as_mut_ptr(),
                std::ptr::null_mut(),
                8,
                8,
            ),
            -1
        );
        assert_eq!(
            dequantize_ternary(std::ptr::null(), scales.as_ptr(), output.as_mut_ptr(), 8, 8,),
            -1
        );
        assert_eq!(
            dequantize_ternary(packed.as_ptr(), std::ptr::null(), output.as_mut_ptr(), 8, 8,),
            -1
        );
        assert_eq!(
            dequantize_ternary(packed.as_ptr(), scales.as_ptr(), std::ptr::null_mut(), 8, 8,),
            -1
        );

        assert_eq!(
            quantize_int4(
                std::ptr::null(),
                packed.as_mut_ptr(),
                scales.as_mut_ptr(),
                8,
                8,
            ),
            -1
        );
        assert_eq!(
            quantize_int4(
                input.as_ptr(),
                std::ptr::null_mut(),
                scales.as_mut_ptr(),
                8,
                8,
            ),
            -1
        );
        assert_eq!(
            quantize_int4(
                input.as_ptr(),
                packed.as_mut_ptr(),
                std::ptr::null_mut(),
                8,
                8,
            ),
            -1
        );
        assert_eq!(
            dequantize_int4(std::ptr::null(), scales.as_ptr(), output.as_mut_ptr(), 8, 8,),
            -1
        );
        assert_eq!(
            dequantize_int4(packed.as_ptr(), std::ptr::null(), output.as_mut_ptr(), 8, 8,),
            -1
        );
        assert_eq!(
            dequantize_int4(packed.as_ptr(), scales.as_ptr(), std::ptr::null_mut(), 8, 8,),
            -1
        );

        assert_eq!(
            quantize_ternary(
                input.as_ptr(),
                packed.as_mut_ptr(),
                scales.as_mut_ptr(),
                0,
                8,
            ),
            -1
        );
        assert_eq!(
            quantize_int4(
                input.as_ptr(),
                packed.as_mut_ptr(),
                scales.as_mut_ptr(),
                8,
                3,
            ),
            -1
        );
    }

    #[test]
    fn all_quantizers_reject_non_finite_input_before_writing_outputs() {
        let input = [0.0f32, f32::NAN, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut packed = [0xA5u8; 8];
        let mut scales = [0x3F80_0000u32; 2];
        let scale_ptr = scales.as_mut_ptr() as *mut f32;

        assert_eq!(
            quantize_binary(input.as_ptr(), packed.as_mut_ptr(), scale_ptr, 8, 8,),
            -1
        );
        assert_eq!(
            quantize_ternary(input.as_ptr(), packed.as_mut_ptr(), scale_ptr, 8, 8,),
            -1
        );
        assert_eq!(
            quantize_int4(input.as_ptr(), packed.as_mut_ptr(), scale_ptr, 8, 8,),
            -1
        );
        assert!(packed.iter().all(|byte| *byte == 0xA5));
        assert!(scales.iter().all(|bits| *bits == 0x3F80_0000));
    }
}

#[cfg(test)]
mod checked_layout_boundary_tests {
    use super::*;

    #[test]
    fn layout_rejects_zero_oversized_and_padding_overflow_inputs() {
        assert_eq!(checked_layout(0, 8, 1), None);
        assert_eq!(checked_layout(1, 0, 1), None);
        assert_eq!(checked_layout(MAX_TENSOR_ELEMENTS + 1, 1, 1), None);
        assert_eq!(checked_layout(1, MAX_BLOCK_SIZE + 1, 1), None);
        assert_eq!(checked_layout(usize::MAX, 1, 1), None);
        assert_eq!(checked_layout(1, 8, 8), Some((1, 8)));
    }
}

#[cfg(test)]
mod ffi_alignment_boundary_tests {
    use super::*;

    #[test]
    fn f32_ffi_arguments_reject_misaligned_pointers_before_dereference() {
        let input = [1.0f32; 8];
        let mut packed = [0u8; 16];
        let mut output = [0.0f32; 8];
        let mut scales = [1.0f32; 2];
        let mut aligned_bytes = [0u32; 8];
        let misaligned_f32 =
            unsafe { aligned_bytes.as_mut_ptr().cast::<u8>().add(1).cast::<f32>() };
        let misaligned_const = misaligned_f32.cast_const();

        for quantize in [
            quantize_binary as fn(*const f32, *mut u8, *mut f32, usize, usize) -> i32,
            quantize_ternary,
            quantize_int4,
        ] {
            assert_eq!(
                quantize(
                    misaligned_const,
                    packed.as_mut_ptr(),
                    scales.as_mut_ptr(),
                    8,
                    8
                ),
                -1
            );
            assert_eq!(
                quantize(
                    input.as_ptr(),
                    packed.as_mut_ptr(),
                    misaligned_f32,
                    8,
                    8
                ),
                -1
            );
        }

        for dequantize in [
            dequantize_binary as fn(*const u8, *const f32, *mut f32, usize, usize) -> i32,
            dequantize_ternary,
            dequantize_int4,
        ] {
            assert_eq!(
                dequantize(
                    packed.as_ptr(),
                    misaligned_const,
                    output.as_mut_ptr(),
                    8,
                    8
                ),
                -1
            );
            assert_eq!(
                dequantize(
                    packed.as_ptr(),
                    scales.as_ptr(),
                    misaligned_f32,
                    8,
                    8
                ),
                -1
            );
        }
    }
}
