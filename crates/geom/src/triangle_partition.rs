//! Triangles of one material grouped into pieces joined across shared edges: the UV islands, polygons or connected meshes polygon fill selects and the UV island generators colour

use std::collections::HashMap;
use std::hash::Hash;

use glam::Vec2;
use rayon::prelude::*;

use crate::Mesh;

/// Corners closer than one step of this grid (per unit of position or UV) count as the same corner
pub const CORNER_GRID_STEPS: f32 = 1e5;

/// A material's triangles split into groups joined across shared edges
pub struct TrianglePartition {
    /// The triangles of each group
    pub groups: Vec<Vec<u32>>,
    /// The index of each triangle's group
    group_of: GroupLookup,
}

/// Group indices of a run of triangles, indexed from the first one; [`GroupLookup::NONE`] marks a triangle of no group
struct GroupLookup {
    first: u32,
    groups: Vec<u32>,
}

impl GroupLookup {
    const NONE: u32 = u32::MAX;

    /// Room for every triangle in `triangles`, none grouped yet
    fn spanning(triangles: &[u32]) -> Self {
        let (Some(&first), Some(&last)) = (triangles.iter().min(), triangles.iter().max()) else {
            return Self { first: 0, groups: Vec::new() };
        };
        Self { first, groups: vec![Self::NONE; (last - first) as usize + 1] }
    }

    fn slot(&mut self, triangle: u32) -> Option<&mut u32> {
        self.groups.get_mut(triangle.checked_sub(self.first)? as usize)
    }

    fn get(&self, triangle: u32) -> Option<usize> {
        let group = *self.groups.get(triangle.checked_sub(self.first)? as usize)?;
        (group != Self::NONE).then_some(group as usize)
    }
}

impl TrianglePartition {
    /// Group `material`'s triangles of `mesh`: two triangles join when `edges` names a key for both
    pub fn new<K: Eq + Hash>(mesh: &Mesh, material: usize, edges: impl Fn(&Mesh, usize) -> Vec<K>) -> TrianglePartition {
        // Each triangle's edges once, in mesh order so the groups come out the same every time
        let triangles: Vec<u32> = mesh.triangles_of(material).map(|triangle| triangle as u32).collect();
        let mut neighbours = Vec::<Vec<usize>>::new();
        let mut edge_ids = Vec::new();
        let mut offsets = Vec::with_capacity(triangles.len() + 1);
        offsets.push(0);

        // Keep compact edge indices for traversal and release the welding keys before the search
        {
            let mut index_by_edge = HashMap::new();
            for (position, &triangle) in triangles.iter().enumerate() {
                for edge in edges(mesh, triangle as usize) {
                    let index = *index_by_edge.entry(edge).or_insert_with(|| {
                        neighbours.push(Vec::new());
                        neighbours.len() - 1
                    });
                    neighbours[index].push(position);
                    edge_ids.push(index);
                }
                offsets.push(edge_ids.len());
            }
        }

        let mut groups = Vec::new();
        let mut group_of = GroupLookup::spanning(&triangles);
        let mut stack = Vec::new();
        for (start, &triangle) in triangles.iter().enumerate() {
            let group = groups.len() as u32;
            match group_of.slot(triangle) {
                Some(slot) if *slot == GroupLookup::NONE => *slot = group,
                _ => continue,
            }

            let mut members = Vec::new();
            stack.push(start);
            while let Some(position) = stack.pop() {
                members.push(triangles[position]);

                // Visit shared edges once even when many collapsed faces share a key
                for &edge in &edge_ids[offsets[position]..offsets[position + 1]] {
                    for neighbour in std::mem::take(&mut neighbours[edge]) {
                        if let Some(slot) = group_of.slot(triangles[neighbour])
                            && *slot == GroupLookup::NONE
                        {
                            *slot = group;
                            stack.push(neighbour);
                        }
                    }
                }
            }
            groups.push(members);
        }

        TrianglePartition { groups, group_of }
    }

    /// [`TrianglePartition::new`] for edges named by up to three numeric keys per triangle, grouped
    /// by a parallel sort instead of a hash map: the same groups in the same order, each group's
    /// triangles in mesh order
    pub fn from_edge_keys(mesh: &Mesh, material: usize, edges: impl Fn(usize) -> [Option<u64>; 3] + Sync) -> TrianglePartition {
        let triangles: Vec<u32> = mesh.triangles_of(material).map(|triangle| triangle as u32).collect();
        let mut keyed: Vec<(u64, u32)> = triangles
            .par_iter()
            .enumerate()
            .flat_map_iter(|(position, &triangle)| edges(triangle as usize).into_iter().flatten().map(move |key| (key, position as u32)))
            .collect();
        keyed.par_sort_unstable();

        // Join the triangles that name each key, keeping the smallest position as each part's root
        let mut parent: Vec<u32> = (0..triangles.len() as u32).collect();
        let find = |parent: &mut [u32], mut position: u32| {
            while parent[position as usize] != position {
                let grandparent = parent[parent[position as usize] as usize];
                parent[position as usize] = grandparent;
                position = grandparent;
            }
            position
        };
        for run in keyed.chunk_by(|a, b| a.0 == b.0) {
            let mut root = find(&mut parent, run[0].1);
            for &(_, position) in &run[1..] {
                let other = find(&mut parent, position);
                if other != root {
                    let (low, high) = (root.min(other), root.max(other));
                    parent[high as usize] = low;
                    root = low;
                }
            }
        }
        drop(keyed);

        // A part's group is numbered when its first triangle comes up, as the search in `new` numbers them
        let mut group_of = GroupLookup::spanning(&triangles);
        let mut group_of_root = vec![GroupLookup::NONE; triangles.len()];
        let mut groups: Vec<Vec<u32>> = Vec::new();
        for (position, &triangle) in triangles.iter().enumerate() {
            let root = find(&mut parent, position as u32) as usize;
            if group_of_root[root] == GroupLookup::NONE {
                group_of_root[root] = groups.len() as u32;
                groups.push(Vec::new());
            }
            let group = group_of_root[root];
            match group_of.slot(triangle) {
                Some(slot) if *slot == GroupLookup::NONE => *slot = group,
                _ => continue,
            }
            groups[group as usize].push(triangle);
        }

        TrianglePartition { groups, group_of }
    }

    /// The index in [`TrianglePartition::groups`] of the group holding `triangle` (None for a triangle of another material)
    pub fn index_of(&self, triangle: u32) -> Option<usize> {
        self.group_of.get(triangle)
    }

    /// `material`'s UV islands: triangles joined where they share an edge in UV space
    pub fn uv_islands(mesh: &Mesh, material: usize) -> TrianglePartition {
        TrianglePartition::new(mesh, material, uv_edges)
    }

    /// The group holding `triangle` (None for a triangle of another material)
    pub fn group(&self, triangle: u32) -> Option<&[u32]> {
        self.index_of(triangle).and_then(|group| self.groups.get(group)).map(Vec::as_slice)
    }
}

/// Texture coordinates of `triangle`'s corners
fn uv_corners(mesh: &Mesh, triangle: usize) -> Option<[Vec2; 3]> {
    let [first, second, third] = mesh.tri(triangle)?;
    Some([*mesh.uvs.get(first)?, *mesh.uvs.get(second)?, *mesh.uvs.get(third)?])
}

/// `triangle`'s edges in UV space: imports often split vertices along hard edges where the UVs run on, so vertex indices alone break islands apart
pub fn uv_edges(mesh: &Mesh, triangle: usize) -> Vec<([i64; 2], [i64; 2])> {
    let corner = |uv: Vec2| (uv * CORNER_GRID_STEPS).round().to_array().map(|step| step as i64);
    let Some([first, second, third]) = uv_corners(mesh, triangle).map(|uvs| uvs.map(corner)) else { return Vec::new() };

    [(first, second), (second, third), (third, first)].map(|(from, to)| (from.min(to), from.max(to))).to_vec()
}

#[cfg(test)]
mod tests {
    use crate::primitives;

    use super::*;

    #[test]
    fn triangles_sharing_a_key_join_one_group() {
        let mesh = primitives::plane(2.0, 2);
        let singles = TrianglePartition::new(&mesh, 0, |_, _| Vec::<u32>::new());
        let pairs = TrianglePartition::new(&mesh, 0, |_, triangle| vec![triangle / 2]);

        assert_eq!(singles.groups.len(), mesh.triangle_count());
        assert_eq!(pairs.groups.len(), mesh.triangle_count() / 2);
        assert_eq!(pairs.group(3).map(<[u32]>::len), Some(2));
        assert_eq!(pairs.group(99), None);
    }

    #[test]
    fn shared_edges_keep_transitive_neighbors() {
        let mesh = primitives::plane(2.0, 4);
        let groups = TrianglePartition::new(&mesh, 0, |_, triangle| vec![triangle / 4, (triangle + 1) / 4]);

        assert_eq!(groups.groups.len(), 1);
        assert_eq!(groups.group(0).unwrap().len(), mesh.triangle_count());
    }

    #[test]
    #[ignore = "release performance measurement"]
    fn benchmark_shared_edges() {
        use std::hint::black_box;
        use std::time::Instant;

        for subdivisions in [32, 64] {
            let mesh = primitives::plane(2.0, subdivisions);
            for collapsed in [false, true] {
                let mut times = Vec::new();
                for _ in 0..5 {
                    let start = Instant::now();
                    let groups = TrianglePartition::new(&mesh, 0, |mesh, triangle| {
                        if collapsed {
                            vec![(0, 0); 3]
                        } else {
                            let [first, second, third] = mesh.tri(triangle).unwrap();
                            [(first, second), (second, third), (third, first)].map(|(from, to)| (from.min(to), from.max(to))).to_vec()
                        }
                    });
                    assert_eq!(groups.groups.len(), 1);
                    black_box(groups);
                    times.push(start.elapsed().as_secs_f64() * 1000.0);
                }
                times.sort_by(f64::total_cmp);
                eprintln!("{} triangles, collapsed={collapsed}, median={:.3} ms, range={:.3}..{:.3} ms", mesh.triangle_count(), times[2], times[0], times[4]);
            }
        }
    }
}
