#pragma once
#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Surface_mesh.h>
#include <CGAL/property_map.h>
#include <CGAL/bounding_box.h>
#include <CGAL/compute_average_spacing.h>
#include <CGAL/grid_simplify_point_set.h>
#include <CGAL/poisson_surface_reconstruction.h>
#include <CGAL/Real_timer.h>
#include <boost/tuple/tuple.hpp>
#include <cmath>
#include <iostream>
#include <vector>

#if defined(CGAL_USE_GLPK) || defined(CGAL_USE_SCIP)
  #include <CGAL/Shape_detection/Efficient_RANSAC.h>
  #include <CGAL/Polygonal_surface_reconstruction.h>
  #ifdef CGAL_USE_SCIP
    #include <CGAL/SCIP_mixed_integer_program_traits.h>
    using MIP_Solver = CGAL::SCIP_mixed_integer_program_traits<double>;
  #else
    #include <CGAL/GLPK_mixed_integer_program_traits.h>
    using MIP_Solver = CGAL::GLPK_mixed_integer_program_traits<double>;
  #endif
  #define RECON_HAS_POLYGONAL 1
#endif

namespace recon {

using Kernel       = CGAL::Exact_predicates_inexact_constructions_kernel;
using Point        = Kernel::Point_3;
using Vector       = Kernel::Vector_3;
using Pwn          = std::pair<Point, Vector>;
using Surface_mesh = CGAL::Surface_mesh<Point>;

enum class Method { Poisson, Polygonal };

struct PoissonOptions {
    double simplify_factor = 2.0;   // grid cell = factor * avg spacing (higher = fewer points, faster)
    double spacing_factor  = 1.0;   // mesh resolution vs. simplified spacing (higher = coarser, faster)
    double sm_angle        = 20.0;  // min facet angle; lower is faster, below ~20 can hurt quality
    double sm_radius       = 100.0;
    double sm_distance     = 0.25;  // approximation error; higher = coarser, faster
};

class Reconstructor {
public:
    explicit Reconstructor(Method m, PoissonOptions po = {})
        : method_(m), po_(po) {}

    bool run(const std::vector<Pwn>& in, Surface_mesh& out) {
        return method_ == Method::Poisson ? poisson(in, out) : polygonal(in, out);
    }

private:
    Method method_;
    PoissonOptions po_;

    bool poisson(const std::vector<Pwn>& pts, Surface_mesh& out) {
        CGAL::Real_timer t;
        t.start();

        std::vector<Pwn> copy = pts;
        auto params = CGAL::parameters::point_map(CGAL::First_of_pair_property_map<Pwn>());

        // 1. spacing of the full cloud
        double s0 = CGAL::compute_average_spacing<CGAL::Parallel_if_available_tag>(
            copy, 6, params);

        // 2. grid simplify (keeps shape + normals, drops redundant density)
        auto it = CGAL::grid_simplify_point_set(copy, po_.simplify_factor * s0, params);
        copy.erase(it, copy.end());
        copy.shrink_to_fit();

        // 3. spacing of the simplified cloud drives mesh resolution
        double s = CGAL::compute_average_spacing<CGAL::Parallel_if_available_tag>(
            copy, 6, params);
        double spacing = s * po_.spacing_factor;
        std::cout << "Poisson: " << pts.size() << " -> " << copy.size()
                  << " points, spacing = " << spacing << "\n";

        bool ok = CGAL::poisson_surface_reconstruction_delaunay(
            copy.begin(), copy.end(),
            CGAL::First_of_pair_property_map<Pwn>(),
            CGAL::Second_of_pair_property_map<Pwn>(),
            out, spacing, po_.sm_angle, po_.sm_radius, po_.sm_distance);

        std::cout << "Poisson: " << t.time() << " s\n";
        return ok;
    }

#ifdef RECON_HAS_POLYGONAL
    using PNI           = boost::tuple<Point, Vector, int>;
    using Point_vector  = std::vector<PNI>;
    using Point_map     = CGAL::Nth_of_tuple_property_map<0, PNI>;
    using Normal_map    = CGAL::Nth_of_tuple_property_map<1, PNI>;
    using Plane_idx     = CGAL::Nth_of_tuple_property_map<2, PNI>;
    using Traits        = CGAL::Shape_detection::Efficient_RANSAC_traits<
                              Kernel, Point_vector, Point_map, Normal_map>;
    using Ransac        = CGAL::Shape_detection::Efficient_RANSAC<Traits>;
    using RPlane        = CGAL::Shape_detection::Plane<Traits>;
    using Shape_idx_map = CGAL::Shape_detection::Point_to_shape_index_map<Traits>;
    using PSR           = CGAL::Polygonal_surface_reconstruction<Kernel>;

    bool polygonal(const std::vector<Pwn>& pts, Surface_mesh& out) {
        Point_vector points;
        points.reserve(pts.size());
        for (auto& p : pts) points.emplace_back(p.first, p.second, -1);

        // bounding-box diagonal (plain loop, no iterator adaptors)
        CGAL::Bbox_3 bb = points.front().get<0>().bbox();
        for (auto& t : points) bb += t.get<0>().bbox();
        double dx = bb.xmax() - bb.xmin();
        double dy = bb.ymax() - bb.ymin();
        double dz = bb.zmax() - bb.zmin();
        double diag = std::sqrt(dx*dx + dy*dy + dz*dz);

        Ransac ransac;
        ransac.set_input(points);
        ransac.add_shape_factory<RPlane>();

        Ransac::Parameters ep;
        ep.probability      = 0.05;
        ep.min_points       = 200;
        ep.epsilon          = 0.005 * diag;
        ep.cluster_epsilon  = 0.01  * diag;
        ep.normal_threshold = 0.8;
        ransac.detect(ep);

        std::cout << "Polygonal: detected " << ransac.planes().size() << " planes\n";
        if (ransac.planes().size() < 4) return false;

        // Store each point's plane index in the 3rd tuple element
        Shape_idx_map shape_map(points, ransac.planes());
        for (std::size_t i = 0; i < points.size(); ++i)
            points[i].get<2>() = static_cast<int>(get(shape_map, i));

        PSR algo(points, Point_map(), Normal_map(), Plane_idx());
        return algo.reconstruct<MIP_Solver>(out);
    }
#else
    bool polygonal(const std::vector<Pwn>&, Surface_mesh&) {
        std::cerr << "Polygonal reconstruction unavailable: GLPK/SCIP not found.\n";
        return false;
    }
#endif
};

} // namespace recon