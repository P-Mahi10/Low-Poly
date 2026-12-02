#include <cmath>
#include "reconstructor.h"
#include <CGAL/IO/read_points.h>
#include <CGAL/boost/graph/IO/polygon_mesh_io.h>
#include <CGAL/pca_estimate_normals.h>
#include <CGAL/mst_orient_normals.h>
#include <iostream>
#include <string>

using namespace recon;

static std::vector<Pwn> load_points(const std::string& file) {
    std::vector<Pwn> pts;

    // 1. Try reading points + normals from the PLY
    bool ok = CGAL::IO::read_points(
        file, std::back_inserter(pts),
        CGAL::parameters::point_map(CGAL::First_of_pair_property_map<Pwn>())
                         .normal_map(CGAL::Second_of_pair_property_map<Pwn>()));

    bool has_normals = ok && !pts.empty();
    if (has_normals)
        for (auto& p : pts)
            if (p.second == CGAL::NULL_VECTOR) { has_normals = false; break; }

    if (has_normals) {
        std::cout << "Loaded " << pts.size() << " points with normals\n";
        return pts;
    }

    // 2. Fallback: read points only, estimate and orient normals
    pts.clear();
    if (!CGAL::IO::read_points(file, std::back_inserter(pts),
            CGAL::parameters::point_map(CGAL::First_of_pair_property_map<Pwn>()))) {
        std::cerr << "Cannot read " << file << "\n";
        return {};
    }
    std::cout << "Loaded " << pts.size() << " points, estimating normals...\n";

    auto params = CGAL::parameters::point_map(CGAL::First_of_pair_property_map<Pwn>())
                                   .normal_map(CGAL::Second_of_pair_property_map<Pwn>());
    CGAL::pca_estimate_normals<CGAL::Sequential_tag>(pts, 18, params);
    auto first_bad = CGAL::mst_orient_normals(pts, 18, params);
    pts.erase(first_bad, pts.end());
    return pts;
}

int main(int argc, char** argv) {
    std::string input = (argc > 1) ? argv[1] : "points.ply";

    auto pts = load_points(input);
    if (pts.empty()) return 1;

    PoissonOptions po;   // tweak simplify_factor / spacing_factor here
    Reconstructor r(Method::Poisson, po);

    Surface_mesh mesh;
    if (!r.run(pts, mesh)) {
        std::cerr << "poisson reconstruction failed\n";
        return 1;
    }

    CGAL::IO::write_polygon_mesh("out_poisson.ply", mesh,
                                 CGAL::parameters::stream_precision(17));
    std::cout << "Wrote out_poisson.ply (" << num_vertices(mesh) << " vertices, "
              << num_faces(mesh) << " faces)\n";
    return 0;
}