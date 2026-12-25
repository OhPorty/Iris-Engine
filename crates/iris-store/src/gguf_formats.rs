//! Weight formats found in GGUF files.
use half::f16;

/// Unpacks blocks of weights. `None` if the format isn't known.
pub fn unpack(kind: &str, raw: &[u8]) -> Option<Vec<f32>> {
    let (block, _) = size(kind)?;
    let mut out = vec![];
    for b in raw.chunks_exact(block as usize) {
        match kind {
            "Q8_0" => {
                let scale = half(b, 0);
                out.extend(b[2..].iter().map(|&q| q as i8 as f32 * scale));
            }
            "Q4_0" => {
                let scale = half(b, 0);
                out.extend((0..32).map(|i| (nibble(&b[2..], i, 16) as f32 - 8.0) * scale));
            }
            "Q4_K" => with_offsets(b, &mut out, |i| nibble(&b[16 + i / 64 * 32..], i % 64, 32)),
            "Q5_K" => with_offsets(b, &mut out, |i| {
                let group = i / 32;
                nibble(&b[48 + group / 2 * 32..], i % 64, 32) | (b[16 + i % 32] >> group & 1) << 4
            }),
            "Q6_K" => {
                let scale = half(b, 208);
                out.extend((0..256).map(|i| {
                    let j = i % 128;
                    let high = b[128 + i / 128 * 32 + j % 32] >> (j / 32 * 2) & 3;
                    let q = nibble(&b[i / 128 * 64..], j, 64) | high << 4;
                    scale * b[192 + i / 16] as i8 as f32 * (q as f32 - 32.0)
                }));
            }
            "IQ4_XS" => {
                let (scale, high) = (half(b, 0), u16::from_le_bytes([b[2], b[3]]));
                out.extend((0..256).map(|i| {
                    let g = i / 32;
                    let s = (nibble(&b[4..], g / 2 + g % 2 * 4, 4) as i32 | ((high >> (2 * g) & 3) as i32) << 4) - 32;
                    scale * s as f32 * LEVELS[nibble(&b[8 + g * 16..], i % 32, 16) as usize]
                }));
            }
            "IQ3_XXS" => {
                let scale = half(b, 0);
                for g in 0..8 {
                    let word = u32::from_le_bytes(b[66 + g * 4..][..4].try_into().unwrap());
                    let s = scale * (0.5 + (word >> 28) as f32) * 0.5;
                    for i in 0..32 {
                        // Seven signs of every eight are stored; the last makes the number of minuses even.
                        let signs = word >> (i / 8 * 7) & 0x7F;
                        let minus = if i % 8 == 7 { signs.count_ones() } else { signs >> (i % 8) } & 1 == 1;
                        let digit = SHAPES[b[2 + g * 8 + i / 4] as usize * 4 + i % 4] - b'0';
                        let v = s * STEPS[digit as usize];
                        out.push(if minus { -v } else { v });
                    }
                }
            }
            _ => return None,
        }
    }
    Some(out)
}

/// Bytes per block and weights per block.
pub fn size(kind: &str) -> Option<(u64, u64)> {
    Some(match kind {
        "Q4_0" => (18, 32),
        "Q8_0" => (34, 32),
        "Q4_K" => (144, 256),
        "Q5_K" => (176, 256),
        "Q6_K" => (210, 256),
        "IQ3_XXS" => (98, 256),
        "IQ4_XS" => (136, 256),
        _ => return None,
    })
}

fn half(b: &[u8], at: usize) -> f32 {
    f16::from_le_bytes([b[at], b[at + 1]]).to_f32()
}

/// Number `i` of twice `n` 4-bit numbers: the low halves of `n` bytes come first, then the high ones.
fn nibble(b: &[u8], i: usize, n: usize) -> u8 {
    if i < n { b[i] & 15 } else { b[i - n] >> 4 }
}

/// Q4_K and Q5_K: eight groups of 32, each with a 6-bit scale and a 6-bit offset.
fn with_offsets(b: &[u8], out: &mut Vec<f32>, q: impl Fn(usize) -> u8) {
    let (scale, offset) = (half(b, 0), half(b, 2));
    let packed = &b[4..16];
    for g in 0..8 {
        let j = g % 4;
        let (s, o) = if g < 4 {
            (packed[j] & 63, packed[4 + j] & 63)
        } else {
            let last = packed[8 + j];
            (last & 15 | packed[j] >> 2 & 48, last >> 4 | packed[4 + j] >> 2 & 48)
        };
        out.extend((g * 32..(g + 1) * 32).map(|i| scale * s as f32 * q(i) as f32 - offset * o as f32));
    }
}

const LEVELS: [f32; 16] =
    [-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0];
const STEPS: [f32; 8] = [4.0, 12.0, 20.0, 28.0, 36.0, 44.0, 52.0, 62.0];
/// The 256 groups of four sizes that IQ3_XXS can express, one digit each. Part of the file format, from the ggml project
/// (MIT license, Copyright (c) 2023-2026 The ggml authors).
const SHAPES: &[u8; 1024] = b"\
0000200040001100310071000200220013002400370057001010301001102110121052100310231014104510071000202020402011200220\
2220132033207320152075205720103070300130213052300730314073404440754037405740105070502350255053604660017041706170\
3470167010013001010121011201320103012301430174010501001120111111021122111021302101212121122103212721003120310231\
1331643166311041504105410251425164511751506122710471000220021102310202022202620213022402101230125012011221121212\
0312361276120712002220221122712202222222732204225522103201324132073247325342354230527252145247521072307261725472\
1003010321031203320305035603270300132013021313134413641310233023012352232523272311333333034374432743005360532253\
5553416363633663337306734004710453047304350475044714022473240424062466247034543440441544464452543454075450740174\
2174037421051405070500156015621555154125232527252035353501453245724527452055135505654275247542064406640646061216\
1616712646260336633644465056255633663076127630075007700701072307250762170417212754272527003751373337063712471447\
0057205742570367";

#[cfg(test)]
mod tests {
    use super::*;

    /// Sums over blocks of arbitrary bytes, compared with those of ggml's own Python reader.
    #[test]
    fn matches_the_reference_reader() {
        for (kind, sum, last) in EXPECTED {
            let bytes = size(kind).unwrap().0 as usize;
            let mut raw: Vec<u8> = (0..bytes).map(|i| (i * 167 + 41 + i * i % 251) as u8).collect();
            // Scales of an ordinary size.
            for at in match *kind {
                "Q6_K" => vec![208],
                "Q4_K" | "Q5_K" => vec![0, 2],
                _ => vec![0],
            } {
                raw[at..at + 2].copy_from_slice(&f16::from_f32(0.125).to_le_bytes());
            }
            let v = unpack(kind, &raw).unwrap();
            assert_eq!(v.len() as u64, size(kind).unwrap().1);
            let got: f64 = v.iter().enumerate().map(|(i, x)| *x as f64 * (i % 13 + 1) as f64).sum();
            assert_eq!((got, *v.last().unwrap()), (*sum, *last), "{kind}");
        }
    }

    const EXPECTED: &[(&str, f64, f32)] = &[
        ("Q4_0", 16.25, -0.25),
        ("Q8_0", -114.0, 0.625),
        ("Q4_K", 55538.125, 81.625),
        ("Q5_K", 127226.375, 126.25),
        ("Q6_K", -9246.0, 94.5),
        ("IQ3_XXS", -3299.75, 18.125),
        ("IQ4_XS", -1321.75, -155.25),
    ];
}
