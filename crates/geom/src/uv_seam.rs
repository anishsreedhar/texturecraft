//! UV seams: mesh edges two triangles share in 3D but not in UV space

use rayon::prelude::*;

use crate::triangle_partition::CORNER_GRID_STEPS;
use crate::{Mesh, TrianglePartition, UvSeamSide};

/// Edge ends closer than this share a UV position
const SAME_UV: f32 = 1e-5;

/// A vertex without a key
const NO_KEY: u32 = u32::MAX;

/// A UV seam: the same 3D edge on two UV islands; both sides' starts are the same 3D point
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UvSeam {
    pub sides: [UvSeamSide; 2],
}

impl UvSeam {
    /// The seams between triangles of `material`
    ///
    /// Each triangle edge is matched with the edge before it (in triangle and corner order) on the
    /// same welded 3D edge, and the pair is a seam where their UVs differ; the seams come in the
    /// order of their later edges. Large meshes have tens of millions of edges, so they are matched
    /// by a parallel sort of welded vertex numbers rather than a hash map of positions.
    pub fn of_material(mesh: &Mesh, material: usize) -> Vec<UvSeam> {
        let tolerance = position_tolerance(mesh);
        let keys: Vec<Option<[i64; 3]>> = (0..mesh.positions.len()).into_par_iter().map(|index| position_key(mesh, index, tolerance)).collect();
        let welded = key_ranks(&keys);
        drop(keys);

        let triangles: Vec<usize> = mesh.triangles_of(material).collect();
        // Edge `edge` of the triangle at `position`: its welded 3D edge and its side
        let side = |position: usize, edge: usize| -> Option<(u64, UvSeamSide)> {
            let triangle = *triangles.get(position)?;
            let corners = mesh.tri(triangle)?;
            let (first, second, third) = (corners[edge], corners[(edge + 1) % 3], corners[(edge + 2) % 3]);
            let (&first_key, &second_key) = (welded.get(first)?, welded.get(second)?);

            // A pole's collapsed edges have no length to cross
            if first_key == second_key {
                return None;
            }

            let (&first_uv, &second_uv, &interior) = (mesh.uvs.get(first)?, mesh.uvs.get(second)?, mesh.uvs.get(third)?);
            let triangle = triangle as u32;

            // Each side starts at the corner with the smaller key, so both sides run the same way
            Some(if first_key <= second_key {
                (edge_key(first_key, second_key), UvSeamSide { triangle, start: first_uv, end: second_uv, interior })
            } else {
                (edge_key(second_key, first_key), UvSeamSide { triangle, start: second_uv, end: first_uv, interior })
            })
        };
        let order = |sequence: u64| ((sequence / 3) as usize, (sequence % 3) as usize);

        let mut edges: Vec<(u64, u64)> = (0..triangles.len() as u64 * 3)
            .into_par_iter()
            .filter_map(|sequence| {
                let (position, edge) = order(sequence);
                side(position, edge).map(|(key, _)| (key, sequence))
            })
            .collect();
        edges.par_sort_unstable();

        let mut seams: Vec<(u64, UvSeam)> = edges
            .par_chunk_by(|a, b| a.0 == b.0)
            .flat_map_iter(|run| {
                run.windows(2).filter_map(|pair| {
                    let (earlier, later) = (order(pair[0].1), order(pair[1].1));
                    let ((_, other), (_, side)) = (side(earlier.0, earlier.1)?, side(later.0, later.1)?);
                    (side.start.distance(other.start) > SAME_UV || side.end.distance(other.end) > SAME_UV)
                        .then_some((pair[1].1, UvSeam { sides: [other, side] }))
                })
            })
            .collect();
        drop(edges);
        seams.par_sort_unstable_by_key(|(sequence, _)| *sequence);

        seams.into_iter().map(|(_, seam)| seam).collect()
    }

    /// Islands for seam padding, joined only where both the UVs and the surface continue
    pub fn islands_of(mesh: &Mesh, material: usize) -> TrianglePartition {
        let tolerance = position_tolerance(mesh);
        let keys: Vec<Option<([i64; 3], [i64; 2])>> = (0..mesh.positions.len())
            .into_par_iter()
            .map(|index| {
                let position = position_key(mesh, index, tolerance)?;
                let uv = (*mesh.uvs.get(index)? * CORNER_GRID_STEPS).round().to_array().map(|step| step as i64);
                Some((position, uv))
            })
            .collect();
        let corners = key_ranks(&keys);
        drop(keys);

        TrianglePartition::from_edge_keys(mesh, material, |triangle| {
            let Some(ids) = mesh.tri(triangle).map(|corners_of| corners_of.map(|corner| corners.get(corner).copied().filter(|&id| id != NO_KEY))) else {
                return [None; 3];
            };
            let [Some(first), Some(second), Some(third)] = ids else { return [None; 3] };

            [(first, second), (second, third), (third, first)].map(|(start, end)| (start != end).then(|| edge_key(start.min(end), start.max(end))))
        })
    }
}

/// One key for an edge between the vertices numbered `low` and `high`
fn edge_key(low: u32, high: u32) -> u64 {
    (u64::from(low) << 32) | u64::from(high)
}

/// Number each key by its rank among the distinct keys, so equal keys get equal numbers and the
/// numbers keep the keys' order; a missing key gets [`NO_KEY`]
fn key_ranks<K: Ord + Copy + Send + Sync>(keys: &[Option<K>]) -> Vec<u32> {
    let mut sorted: Vec<u32> = (0..keys.len() as u32).filter(|&index| keys[index as usize].is_some()).collect();
    sorted.par_sort_unstable_by_key(|&index| keys[index as usize]);
    let mut ranks = vec![NO_KEY; keys.len()];
    let mut rank = 0;
    for (n, &index) in sorted.iter().enumerate() {
        if n > 0 && keys[sorted[n - 1] as usize] != keys[index as usize] {
            rank += 1;
        }
        ranks[index as usize] = rank;
    }
    ranks
}

fn position_tolerance(mesh: &Mesh) -> f32 {
    // Weld positions within a millionth of the mesh size
    const RELATIVE_WELD_TOLERANCE: f32 = 1e-6;
    let (minimum, maximum) = mesh.bounds();
    (maximum - minimum).length().max(RELATIVE_WELD_TOLERANCE) * RELATIVE_WELD_TOLERANCE
}

fn position_key(mesh: &Mesh, index: usize, tolerance: f32) -> Option<[i64; 3]> {
    mesh.positions.get(index).map(|position| position.to_array().map(|value| (value / tolerance).round() as i64))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SubMesh;

    #[test]
    fn a_closed_mesh_has_seams_and_a_single_island_has_none() {
        let sphere = crate::primitives::sphere(1.0, 16, 8);
        let plane = crate::primitives::plane(1.0, 4);
        let seams = UvSeam::of_material(&sphere, 0);

        assert!(!seams.is_empty());
        assert!(seams.iter().all(|seam| seam.sides[0].start != seam.sides[1].start || seam.sides[0].end != seam.sides[1].end));
        assert!(UvSeam::of_material(&plane, 0).is_empty());
    }

    /// The hash-map search `of_material` replaced: each edge meets the latest earlier edge on its 3D edge
    fn reference_seams(mesh: &Mesh, material: usize) -> Vec<UvSeam> {
        let tolerance = position_tolerance(mesh);
        let mut first_sides = std::collections::HashMap::new();
        let mut seams = Vec::new();
        for triangle in mesh.triangles_of(material) {
            let Some(corners) = mesh.tri(triangle) else { continue };
            for edge in 0..3 {
                let (first, second, third) = (corners[edge], corners[(edge + 1) % 3], corners[(edge + 2) % 3]);
                let (Some(first_key), Some(second_key)) = (position_key(mesh, first, tolerance), position_key(mesh, second, tolerance)) else { continue };
                if first_key == second_key {
                    continue;
                }
                let (Some(&first_uv), Some(&second_uv), Some(&interior)) = (mesh.uvs.get(first), mesh.uvs.get(second), mesh.uvs.get(third)) else { continue };
                let triangle = triangle as u32;
                let (key, side) = if first_key <= second_key {
                    ((first_key, second_key), UvSeamSide { triangle, start: first_uv, end: second_uv, interior })
                } else {
                    ((second_key, first_key), UvSeamSide { triangle, start: second_uv, end: first_uv, interior })
                };
                let Some(other) = first_sides.insert(key, side) else { continue };
                if side.start.distance(other.start) > SAME_UV || side.end.distance(other.end) > SAME_UV {
                    seams.push(UvSeam { sides: [other, side] });
                }
            }
        }
        seams
    }

    /// The hash-map partition `islands_of` replaced
    fn reference_islands(mesh: &Mesh, material: usize) -> TrianglePartition {
        let tolerance = position_tolerance(mesh);
        TrianglePartition::new(mesh, material, |mesh, triangle| {
            let corner_key = |index| {
                let position = position_key(mesh, index, tolerance)?;
                let uv = (*mesh.uvs.get(index)? * CORNER_GRID_STEPS).round().to_array().map(|step| step as i64);
                Some((position, uv))
            };
            let Some([first, second, third]) = mesh.tri(triangle).map(|corners| corners.map(corner_key)) else { return Vec::new() };
            let [Some(first), Some(second), Some(third)] = [first, second, third] else { return Vec::new() };
            [(first, second), (second, third), (third, first)]
                .into_iter()
                .filter(|(start, end)| start != end)
                .map(|(start, end)| (start.min(end), start.max(end)))
                .collect()
        })
    }

    /// Parts that make seams, poles, an edge shared by four triangles (two copies of a cube, one
    /// with moved UVs), a seamless plane, a weld within the tolerance and degenerate triangles,
    /// shuffled into two interleaved materials
    fn mixed_mesh() -> Mesh {
        use glam::{Vec2, Vec3};
        let mut moved_cube = crate::primitives::cube(1.0);
        moved_cube.uvs.iter_mut().for_each(|uv| *uv = *uv * 0.5 + Vec2::splat(0.25));
        let parts = [
            (crate::primitives::sphere(1.0, 16, 8), Vec3::ZERO),
            (crate::primitives::torus(1.0, 0.3, 16, 8), Vec3::new(3.0, 0.0, 0.0)),
            (crate::primitives::cube(1.0), Vec3::new(0.0, 3.0, 0.0)),
            (moved_cube, Vec3::new(0.0, 3.0, 0.0)),
            (crate::primitives::plane(1.0, 4), Vec3::new(0.0, -3.0, 0.0)),
        ];
        let mut mesh = Mesh::default();
        let mut triangles: Vec<[u32; 3]> = Vec::new();
        for (part, offset) in &parts {
            let base = mesh.positions.len() as u32;
            mesh.positions.extend(part.positions.iter().map(|p| *p + *offset));
            mesh.normals.extend(&part.normals);
            mesh.uvs.extend(&part.uvs);
            triangles.extend(part.indices.as_chunks::<3>().0.iter().map(|t| t.map(|i| i + base)));
        }
        // A corner welded to the plane's first corner across a different UV, and degenerate triangles
        let plane = mesh.positions.len() as u32 - crate::primitives::plane(1.0, 4).positions.len() as u32;
        let near = mesh.positions.len() as u32;
        mesh.positions.push(mesh.positions[plane as usize] + Vec3::splat(1e-9));
        mesh.normals.push(Vec3::Z);
        mesh.uvs.push(Vec2::new(0.9, 0.9));
        triangles.extend([[near, plane + 1, plane + 2], [0, 0, 1], [plane, plane, plane]]);

        let mut order: Vec<usize> = (0..triangles.len()).collect();
        order.sort_by_key(|&i| (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17));
        mesh.indices = order.iter().flat_map(|&i| triangles[i]).collect();
        let third = (order.len() / 3 * 3) as u32;
        mesh.submeshes = [(0, 0), (1, third), (0, third * 2)]
            .iter()
            .map(|&(material, start)| SubMesh { name: String::new(), material, start, count: third.min(mesh.indices.len() as u32 - start) })
            .collect();
        mesh.materials = vec!["A".into(), "B".into()];
        mesh.tangents = vec![glam::Vec4::X; mesh.positions.len()];
        mesh
    }

    #[test]
    fn seams_and_islands_match_the_hash_map_search() {
        let mesh = mixed_mesh();
        for material in 0..2 {
            let seams = UvSeam::of_material(&mesh, material);
            assert!(!seams.is_empty());
            assert_eq!(seams, reference_seams(&mesh, material), "material {material}: the same seams in the same order");

            let (islands, reference) = (UvSeam::islands_of(&mesh, material), reference_islands(&mesh, material));
            assert_eq!(islands.groups.len(), reference.groups.len());
            for triangle in 0..mesh.triangle_count() as u32 {
                assert_eq!(islands.index_of(triangle), reference.index_of(triangle), "material {material}, triangle {triangle}");
            }
            for (group, reference_group) in islands.groups.iter().zip(&reference.groups) {
                let mut sorted = reference_group.clone();
                sorted.sort_unstable();
                assert_eq!(*group, sorted);
            }
        }
    }
}
