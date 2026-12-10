//--------------------------------------------------------------
// new knots inserter object
//
// Tom Peterka
// Argonne National Laboratory
// tpeterka@mcs.anl.gov
//--------------------------------------------------------------

#ifndef _NEW_KNOTS_HPP
#define _NEW_KNOTS_HPP

#include    <mfa/mfa_data.hpp>
#include    <mfa/mfa.hpp>
#include    <mfa/encode.hpp>
#include    <mfa/decode.hpp>

#include    <Eigen/Dense>
#include    <vector>
#include    <set>
#include    <iostream>
#include    <atomic>
#include    <mutex>

typedef Eigen::MatrixXf MatrixXf;
typedef Eigen::MatrixXi MatrixXi;
typedef Eigen::VectorXf VectorXf;
typedef Eigen::VectorXi VectorXi;

using namespace std;

// return codes for splitting a knot span in one dimension
#define MFA_SPLIT_NEW       0       // span can be split by inserting a new knot
#define MFA_SPLIT_EXISTING  1       // span is already split by an existing (deeper level) knot
#define MFA_SPLIT_FEW_PTS   2       // invalid: span has fewer than 2 input points
#define MFA_SPLIT_EMPTY     3       // invalid: split would leave an empty span

namespace mfa
{
    template <typename T>                                   // float or double
    class NewKnots
    {
    private:
        size_t                  dom_dim;                            // dimensionality of parameter space
        const PointSet<T>&      input;                              // input points
        MFA_Data<T>&            mfa_data;                           // mfa data

    public:

        NewKnots(
                MFA_Data<T>&        mfa_data_,
                const PointSet<T>&  input_) :
            dom_dim(mfa_data_.dom_dim),
            input(input_),
            mfa_data(mfa_data_) {}

        ~NewKnots() {}

        // inserts a set of knots (in all dimensions) into the original knot set
        void OrigInsertKnots(
                vector<vector<T>>&          new_knots,              // new knots
                vector<vector<int>>&        new_levels,             // new knot levels
                vector<vector<KnotIdx>>&    inserted_knot_idxs)     // (output) indices in each dim. of inserted knots in full knot vector after insertion
        {
            // debug
//             fmt::print(stderr, "Inserting knots with OrigInsertKnots()\n");

            vector<vector<T>> temp_knots(dom_dim);
            vector<vector<int>> temp_levels(dom_dim);
            inserted_knot_idxs.resize(dom_dim);

            // insert new_knots into knots: replace old knots with union of old and new (in temp_knots)
            for (size_t k = 0; k < dom_dim; k++)                // for all domain dimensions
            {
                inserted_knot_idxs[k].clear();
                auto ninserted = mfa_data.tmesh.all_knots[k].size();      // number of new knots inserted

                // manual walk along old and new knots so that levels can be inserted along with knots
                // ie, that's why std::set_union cannot be used
                auto ak = mfa_data.tmesh.all_knots[k].begin();
                auto al = mfa_data.tmesh.all_knot_levels[k].begin();
                auto nk = new_knots[k].begin();
                auto nl = new_levels[k].begin();
                while (ak != mfa_data.tmesh.all_knots[k].end() || nk != new_knots[k].end())
                {
                    if (ak == mfa_data.tmesh.all_knots[k].end())
                    {
                        temp_knots[k].push_back(*nk++);
                        temp_levels[k].push_back(*nl++);
                        inserted_knot_idxs[k].push_back(temp_knots[k].size() - 1);
                    }
                    else if (nk == new_knots[k].end())
                    {
                        temp_knots[k].push_back(*ak++);
                        temp_levels[k].push_back(*al++);
                    }
                    else if (*ak < *nk)
                    {
                        temp_knots[k].push_back(*ak++);
                        temp_levels[k].push_back(*al++);
                    }
                    else if (*nk < *ak)
                    {
                        temp_knots[k].push_back(*nk++);
                        temp_levels[k].push_back(*nl++);
                        inserted_knot_idxs[k].push_back(temp_knots[k].size() - 1);
                    }
                    else if (*ak == *nk)
                    {
                        temp_knots[k].push_back(*ak++);
                        temp_levels[k].push_back(*al++);
                        nk++;
                        nl++;
                    }
                }

                // in case of single tensor and structured data, don't allow more control points than input points
                if (mfa_data.tmesh.tensor_prods.size() == 1 && input.is_structured() &&
                        mfa_data.tmesh.tensor_prods[0].nctrl_pts(k) + inserted_knot_idxs[k].size() > input.ndom_pts(k))
                {
                    fmt::print(stderr, "WARNING: OrigInsertKnots(): Unable to insert {} knots in dimension {} because {} control points would outnumber {} input points.\n",
                            inserted_knot_idxs[k].size(), k, mfa_data.tmesh.tensor_prods[0].nctrl_pts(k) + inserted_knot_idxs[k].size(), input.ndom_pts(k));
                    if (mfa_data.tmesh.tensor_prods[0].nctrl_pts(k) > input.ndom_pts(k))
                    {
                        fmt::print(stderr, "ERROR: OrigInsertKnots(): control points already outnumber input points in dimension {}. This should not happen.\n", k);
                        abort();
                    }
                    size_t nknots = input.ndom_pts(k) - mfa_data.tmesh.tensor_prods[0].nctrl_pts(k);
                    inserted_knot_idxs[k].resize(nknots);
                    new_knots[k].resize(nknots);
                    new_levels[k].resize(nknots);
                    fmt::print(stderr, "WARNING: Inserting {} knots instead.\n", nknots);
                }

                for (auto i = 0; i < inserted_knot_idxs[k].size(); i++)
                {
                    auto idx = inserted_knot_idxs[k][i];
                    mfa_data.tmesh.insert_knot_at_pos(k, idx, temp_levels[k][idx], temp_knots[k][idx], input.params->param_grid);
                }
            }   // for all domain dimensions

#ifdef MFA_OVERLAYS
            // knot insertion shifted global knot indices; rebuild the knot->tensor hash maps
            mfa_data.tmesh.hash_all_tensors();
            mfa_data.tmesh.hash_all_tensors_dim();
#endif
        }

        // inserts a set of knots (in all dimensions) into all_knots of the tmesh
        // this version is for global solve, also called inside of local solve
        // returns idx of parent tensor containing new knot to be inserted (assuming single knot insertion)
        int InsertKnots(
                vector<vector<T>>&          new_knots,              // new knots
                vector<vector<int>>&        new_levels,             // new knot levels
                vector<vector<KnotIdx>>&    inserted_knot_idxs)     // (output) indices in each dim. of inserted knots in full knot vector after insertion
        {
            vector<vector<T>> temp_knots(dom_dim);
            vector<vector<int>> temp_levels(dom_dim);
            inserted_knot_idxs.resize(dom_dim);

            // insert new_knots into knots: replace old knots with union of old and new (in temp_knots)
            for (size_t k = 0; k < dom_dim; k++)                // for all domain dimensions
            {
                inserted_knot_idxs[k].clear();
                auto ninserted = mfa_data.tmesh.all_knots[k].size();      // number of new knots inserted

                // manual walk along old and new knots so that levels can be inserted along with knots
                // ie, that's why std::set_union cannot be used
                auto ak = mfa_data.tmesh.all_knots[k].begin();
                auto al = mfa_data.tmesh.all_knot_levels[k].begin();
                auto nk = new_knots[k].begin();
                auto nl = new_levels[k].begin();
                while (ak != mfa_data.tmesh.all_knots[k].end() || nk != new_knots[k].end())
                {
                    if (ak == mfa_data.tmesh.all_knots[k].end())
                    {
                        temp_knots[k].push_back(*nk++);
                        temp_levels[k].push_back(*nl++);
                        inserted_knot_idxs[k].push_back(temp_knots[k].size() - 1);
                    }
                    else if (nk == new_knots[k].end())
                    {
                        temp_knots[k].push_back(*ak++);
                        temp_levels[k].push_back(*al++);
                    }
                    else if (*ak < *nk)
                    {
                        temp_knots[k].push_back(*ak++);
                        temp_levels[k].push_back(*al++);
                    }
                    else if (*nk < *ak)
                    {
                        temp_knots[k].push_back(*nk++);
                        temp_levels[k].push_back(*nl++);
                        inserted_knot_idxs[k].push_back(temp_knots[k].size() - 1);
                    }
                    else if (*ak == *nk)
                    {
                        temp_knots[k].push_back(*ak++);
                        temp_levels[k].push_back(*al++);
                        nk++;
                        nl++;
                    }
                }

                // in case of single tensor and structured data, don't allow more control points than input points
                if (mfa_data.tmesh.tensor_prods.size() == 1 && input.is_structured() &&
                        mfa_data.tmesh.tensor_prods[0].nctrl_pts(k) + inserted_knot_idxs[k].size() > input.ndom_pts(k))
                {
                    fmt::print(stderr, "WARNING: InsertKnots(): Unable to insert {} knots in dimension {} because {} control points would outnumber {} input points.\n",
                            inserted_knot_idxs[k].size(), k, mfa_data.tmesh.tensor_prods[0].nctrl_pts(k) + inserted_knot_idxs[k].size(), input.dom_pts(k));
                    if (mfa_data.tmesh.tensor_prods[0].nctrl_pts(k) > input.ndom_pts(k))
                    {
                        fmt::print(stderr, "ERROR: InsertKnots(): control points already outnumber input points in dimension {}. This should not happen.\n", k);
                        abort();
                    }
                    size_t nknots = input.ndom_pts(k) - mfa_data.tmesh.tensor_prods[0].nctrl_pts(k);
                    inserted_knot_idxs[k].resize(nknots);
                    new_knots[k].resize(nknots);
                    new_levels[k].resize(nknots);
                    fmt::print(stderr, "WARNING: Inserting {} knots instead.\n", nknots);
                }

                // insert the knots into the tmesh
                for (auto i = 0; i < inserted_knot_idxs[k].size(); i++)
                {
                    auto idx = inserted_knot_idxs[k][i];
                    mfa_data.tmesh.insert_knot(k, idx, temp_levels[k][idx], temp_knots[k][idx], input.params->param_grid);
                }
            }   // for all domain dimensions

#ifdef MFA_OVERLAYS
            // knot insertion shifted global knot indices; rebuild the knot->tensor hash maps
            mfa_data.tmesh.hash_all_tensors();
            mfa_data.tmesh.hash_all_tensors_dim();
#endif

            // find parent tensor (assumes only one knot being inserted)
            vector<KnotIdx> inserted_knot_idx(dom_dim);
            for (auto j = 0; j < dom_dim; j++)
                inserted_knot_idx[j] = inserted_knot_idxs[j][0];    // there is only one inserted knot, index 0, but dimensions are switched, hence the copy
            return mfa_data.tmesh.search_tensors(inserted_knot_idx, mfa_data.p / 2);
        }

        // inserts a set of knots (in all dimensions) into the original knot set
        // this version is for local solve
        // returns idx of parent tensor containing new knot to be inserted (assuming single knot insertion)
        int InsertKnots(
                vector<vector<T>>&          new_knots,              // new knots
                vector<vector<int>>&        new_levels,             // new knot levels
                vector<vector<KnotIdx>>&    inserted_knot_idxs,     // (output) indices in each dim. of inserted knots in full knot vector after insertion
                vector<VectorXi>&           new_nctrl_pts,          // (output) new number of control points in each dim. from P&T knot insertion, one std::vector element for each knot inserted
                vector<MatrixX<T>>&         new_ctrl_pts,           // (output) new control points from P&T knot insertion, one std::vector element for each knot inserted
                vector<VectorX<T>>&         new_weights)            // (output) new weights from P&T knot insertion, one std::vector element for each knot inserted
        {
            // insert new_knots into knots: replace old knots with union of old and new (in temp_knots)
            int parent_tensor_idx = InsertKnots(new_knots, new_levels, inserted_knot_idxs);

            int nnew_knots = new_knots[0].size();                   // number of new knots being inserted
            VectorX<T> param(dom_dim);                          // current knot to be inserted
            new_nctrl_pts.resize(nnew_knots);
            new_ctrl_pts.resize(nnew_knots);
            new_weights.resize(nnew_knots);
            vector<KnotIdx> inserted_idx(dom_dim);

            TensorProduct<T>& t = mfa_data.tmesh.tensor_prods[parent_tensor_idx];
            for (auto i = 0; i < nnew_knots; i++)
            {
                new_nctrl_pts[i].resize(dom_dim);
                for (auto k = 0; k < dom_dim; k++)
                    (new_nctrl_pts[i])(k) = t.nctrl_pts(k) + 1;
                new_ctrl_pts[i].resize(new_nctrl_pts[i].prod(), t.ctrl_pts.cols());
                new_weights[i].resize(new_ctrl_pts[i].rows());
                // linear local solve does not solve for weights; set to 1
                new_weights[i] = VectorX<T>::Ones(new_weights[i].size());
            }

            return parent_tensor_idx;
        }

        // for debugging: checks all knot spans for at least one input point and for nondecreasing order
        // returns true if all spans check out
        bool CheckAllSpans()
        {
            // typing shortcuts
            Tmesh<T>&                   tmesh                   = mfa_data.tmesh;
            vector<vector<T>>&          all_knots               = tmesh.all_knots;
            vector<vector<ParamIdx>>&   all_knot_param_idxs     = tmesh.all_knot_param_idxs;
            int&                        dom_dim                 = mfa_data.dom_dim;
            VectorXi&                   p                       = mfa_data.p;

            for (auto k = 0; k < dom_dim; k++)
            {
                for (auto j = p(k); j < all_knots[k].size() - p(k) - 1; j++)
                {
                    size_t min = mfa_data.tmesh.all_knot_param_idxs[k][j];
                    size_t max = mfa_data.tmesh.all_knot_param_idxs[k][j + 1];
                    T min_param = input.params->param_grid[k][min];
                    T max_param = input.params->param_grid[k][max];

                    if (all_knots[k][j] > all_knots[k][j + 1])
                    {
                        fmt::print(stderr, "WARNING: CheckAllSpans(): knots are out of order (should be monotone nondecreasing)\n");
                        fmt::print(stderr, "         span [{} - {}]\n", all_knots[k][j], all_knots[k][j + 1]);
                        return false;
                    }
                    if (max - min <= 0)
                    {
                        fmt::print(stderr, "WARNING: CheckAllSpans(): dim {} span {} does not have an input point\n", k, j);
                        fmt::print(stderr, "         span [{} - {}] min {} max {} min_param {} max_param {}\n",
                                all_knots[k][j], all_knots[k][j + 1], min, max, min_param, max_param);
                        return false;
                    }
                    if (min_param < all_knots[k][j])
                    {
                        fmt::print(stderr, "WARNING: CheckAllSpans(): dim {} span {} min param < range of knot span.\n", k, j);
                        fmt::print(stderr, "         span [{} - {}] min {} max {} min_param {} max_param {}\n",
                                all_knots[k][j], all_knots[k][j + 1], min, max, min_param, max_param);
                        return false;
                    }
                    if (min_param >= all_knots[k][j + 1])
                    {
                        fmt::print(stderr, "WARNING: CheckAllSpans(): dim {} span {} min param >= range of knot span.\n", k, j);
                        fmt::print(stderr, "         span [{} - {}] min {} max {} min_param {} max_param {}\n",
                                all_knots[k][j], all_knots[k][j + 1], min, max, min_param, max_param);
                        return false;
                    }
                    if (max < input.params->param_grid[k].size() - 1 && max_param < all_knots[k][j + 1])
                    {
                        fmt::print(stderr, "WARNING: CheckAllSpans(): dim {} span {} max param < range of next knot span.\n", k, j);
                        fmt::print(stderr, "         span [{} - {}] min {} max {} min_param {} max_param {}\n",
                                all_knots[k][j], all_knots[k][j + 1], min, max, min_param, max_param);
                        return false;
                    }
                }
            }
            return true;
        }

        // computes error in knot spans and finds all new knots (in all dimensions at once) that should be inserted at one level
        // returns true if no change in knots; all tensors at the parent level are done
        bool AllErrorSpans(
                int                         parent_level,           // level of parent tensor to check
                VectorX<T>                  extents,                // extents in each dimension, for normalizing error (size 0 means do not normalize)
                T                           err_limit,              // max. allowed error, assumed to be normalized
                bool                        saved_basis,            // whether basis functions were saved and can be re-used
                vector<TensorProduct<T>>&   new_tensors,            // new tensors scheduled to be added (knot spans in these will be skipped)
                vector<TensorIdx>&          parent_tensor_idxs,     // (output) idx of parent tensor of each new knot to be inserted
                vector<vector<KnotIdx>>&    new_knot_idxs,          // (output) indices in each dim. of (unique) new knots in full knot vector after insertion
                vector<vector<T>>&          new_knots,              // (output) knot values in each dim. of knots to be inserted (unique)
                ErrorStats<T>&              error_stats)            // (output) error statistics
        {
            bool retval                     = true;
            error_stats.max_abs_err         = 0.0;
            error_stats.max_norm_err        = 0.0;
            error_stats.sum_sq_abs_errs     = 0.0;
            error_stats.sum_sq_norm_errs    = 0.0;

            VectorXi            derivs;                             // size 0 means unused
            DecodeInfo<T>       decode_info(mfa_data, derivs);      // reusable decode point info for calling VolPt repeatedly

            // typing shortcuts
            auto&   tmesh                   = mfa_data.tmesh;
            auto&   all_knots               = tmesh.all_knots;
            auto&   all_knot_levels         = tmesh.all_knot_levels;
            auto&   all_knot_param_idxs     = tmesh.all_knot_param_idxs;
            auto&   tensor_prods            = tmesh.tensor_prods;
            auto&   dom_dim                 = mfa_data.dom_dim;
            auto&   p                       = mfa_data.p;

            Decoder<T>          decoder(mfa_data, 1);
            VectorX<T>          param(dom_dim);                         // parameters of domain point
            VectorX<T>          cpt(tensor_prods[0].ctrl_pts.cols());   // decoded point

            // new knot when splitting a knot span
            vector<KnotIdx> new_knot_idx(dom_dim);
            vector<T>       new_knot_val(dom_dim);

            if (!extents.size())
                extents = VectorX<T>::Ones(input.pt_dim);

            // parameters for vol iterator over knot spans in a tensor product and parameters in a knot span
            VectorXi sub_npts(dom_dim);
            VectorXi sub_starts(dom_dim);
            VectorXi all_npts(dom_dim);
            VectorXi span_ijk(dom_dim);
            VectorXi param_ijk(dom_dim);

            VolIterator dom_iter(input.ndom_pts());                       // iterator over input domain points
#if defined(MFA_OVERLAYS) && defined(MFA_DECODE_BOX) && !defined(MFA_TBB)
            typename Decoder<T>::TmeshBox box;                          // per-span decode tables (serial)
#endif

            // bad spans that cannot be split in any dimension (already at input point resolution)
            // these errors are dropped from further refinement and are reported in a warning
            std::atomic<size_t> ndropped(0);                            // number of dropped spans
            std::mutex          dropped_mutex;
            T                   max_dropped_err = 0.0;                  // max normalized error in a dropped span
            auto record_dropped = [&](T err_)
            {
                ndropped++;
                std::lock_guard<std::mutex> lock(dropped_mutex);
                max_dropped_err = std::max(max_dropped_err, err_);
            };

#ifdef MFA_DEBUG_ADAPTIVE
            // debug counters for diagnosing why errors are not refined
            std::atomic<size_t> dbg_nspans(0);                          // spans checked
            std::atomic<size_t> dbg_nbad(0);                            // spans with error > err_limit
            std::atomic<size_t> dbg_nsplit(0);                          // bad spans that were split
            std::atomic<size_t> dbg_nrefused(0);                        // bad spans refused (not split)
            std::atomic<size_t> dbg_ncodes[2][4];                       // [dim][code] for refused spans (dom_dim <= 2 only)
            std::atomic<size_t> dbg_nsplittable_other(0);               // refused, but at least one dim was splittable
            for (auto a = 0; a < 2; a++) for (auto b = 0; b < 4; b++) dbg_ncodes[a][b] = 0;
            std::mutex          dbg_mutex;
            T                   dbg_max_refused_err = 0.0;              // max error in a refused span
            vector<KnotIdx>     dbg_worst_span(dom_dim);                // global knot idx of worst refused span
            vector<size_t>      dbg_worst_npts(dom_dim);                // input points per dim in worst refused span
            TensorIdx           dbg_worst_tidx = 0;
            auto dbg_record = [&](const VectorXi& span_ijk_, TensorProduct<T>& t_, TensorIdx tidx_, T err_)
            {
                dbg_nbad++;
                dbg_nrefused++;
                vector<KnotIdx> nki(dom_dim);
                vector<T>       nkv(dom_dim);
                bool any_ok = false;
                for (auto j = 0; j < dom_dim; j++)
                {
                    int code = split_span_dim(j, span_ijk_, t_, nki, nkv);
                    if (j < 2)
                        dbg_ncodes[j][code]++;
                    if (code < MFA_SPLIT_FEW_PTS)
                        any_ok = true;
                }
                if (any_ok)
                    dbg_nsplittable_other++;
                std::lock_guard<std::mutex> lock(dbg_mutex);
                if (err_ > dbg_max_refused_err)
                {
                    dbg_max_refused_err = err_;
                    dbg_worst_tidx      = tidx_;
                    for (auto j = 0; j < dom_dim; j++)
                    {
                        KnotIdx k0 = t_.knot_idxs[j][span_ijk_(j)];
                        KnotIdx k1 = t_.knot_idxs[j][span_ijk_(j) + 1];
                        dbg_worst_span[j] = k0;
                        dbg_worst_npts[j] = all_knot_param_idxs[j][k1] - all_knot_param_idxs[j][k0];
                    }
                }
            };
#endif

            for (auto tidx = 0; tidx < tensor_prods.size(); tidx++)     // for all tensors
            {
                TensorProduct<T>& t = tensor_prods[tidx];

                if (t.level != parent_level || t.done)
                    continue;

                // setup vol iterator over knot spans

                // adjust range of knot spans to include interior spans with input points, skipping repeated knots at global edges
                for (auto j = 0; j < dom_dim; j++)
                {
                    KnotIdx min = t.knot_mins[j] == 0 ? p(j) : 0;
                    KnotIdx max = t.knot_maxs[j] == all_knots[j].size() - 1 ?
                        t.knot_idxs[j].size() - p(j) - 1 : t.knot_idxs[j].size() - 1;

                    sub_npts(j)     = max - min;
                    all_npts(j)     = t.knot_idxs[j].size() - 1;
                    sub_starts(j)   = min;
                }

                VolIterator span_iter(sub_npts, sub_starts, all_npts);

// #if 0            // debug: turn off TBB for reproducible results, fast but not reproducible when TBB is on

#ifdef MFA_TBB      // TBB version

                // thread-local objects
                // ref: https://www.threadingbuildingblocks.org/tutorial-intel-tbb-thread-local-storage
                enumerable_thread_specific<ErrorStats<T>>           thread_error_stats(0.0, 0.0, 0.0, 0.0);     // error statistics
                enumerable_thread_specific<vector<TensorIdx>>       thread_parent_tensor_idxs;                  // idx of parent tensor of each new knot to be inserted
                enumerable_thread_specific<vector<vector<KnotIdx>>> thread_new_knot_idxs(dom_dim);              // multidim indixes of (unique) new knots in full knot vector after insertion
                enumerable_thread_specific<vector<vector<T>>>       thread_new_knots(dom_dim);                  // multidim knot values of knots to be inserted (unique)

                // iterate over spans
                static affinity_partitioner ap;
                parallel_for (blocked_range<size_t>(0, span_iter.tot_iters()), [&] (blocked_range<size_t>& r)
                {
                    // thread-private data
                    vector<KnotIdx> new_knot_idx(dom_dim);                  // new knot idx
                    vector<T>       new_knot_val(dom_dim);                  // new knot value
                    DecodeInfo<T>   decode_info(mfa_data, derivs);          // decode info
                    VectorXi        param_ijk(dom_dim);                     // multidim index of parameter
                    VectorXi        span_ijk(dom_dim);                      // multidim index of knot span
                    VectorX<T>      cpt(tensor_prods[0].ctrl_pts.cols());   // evaluated point
                    VectorX<T>      param(dom_dim);                         // parameters for one point
                    vector<KnotIdx> knot(dom_dim);                          // multidim index of one knot
                    VectorXi        sub_npts(dom_dim);                      // for defining param_iter VolIterator
                    VectorXi        sub_starts(dom_dim);                    // for defining param_iter VolIterator
                    VectorXi        all_npts(dom_dim);                      // for defining param_iter VolIterator

                    for (auto k = r.begin(); k < r.end(); k++)
                    {
                        span_iter.idx_ijk(k, span_ijk);

                        // convert span to knot index (left edge of span) in the current tensor
                        for (auto j = 0; j < dom_dim; j++)
                            knot[j] = t.knot_idxs[j][span_ijk(j)];

                        // check if knot corresponding to span is inside an already scheduled new tensor; if so, skip the span
                        bool skip_span = false;
                        for (auto i = 0; i < new_tensors.size(); i++)
                        {
                            auto& t1 = new_tensors[i];
                            if (tmesh.in(knot, t1.knot_mins, t1.knot_maxs))
                            {
                                skip_span = true;
                                break;
                            }
                        }
                        if (skip_span)
                            continue;

                        // setup vol iterator over parameters inside of current knot span
                        for (auto j = 0; j < dom_dim; j++)
                        {
                            KnotIdx min_knot_idx    = t.knot_idxs[j][span_ijk(j)];                      // knot idx at start of span
                            KnotIdx max_knot_idx    = t.knot_idxs[j][span_ijk(j) + 1];                  // knot idx at end of span
                            ParamIdx min_param_idx  = all_knot_param_idxs[j][min_knot_idx];             // first point in span
                            ParamIdx end_param_idx  = all_knot_param_idxs[j][max_knot_idx];             // one past last point in span
                            if (end_param_idx == input.params->param_grid[j].size() - 1)                // last span includes param 1.0
                                end_param_idx++;

                            sub_npts(j)      = end_param_idx - min_param_idx;
                            sub_starts(j)    = min_param_idx;
                            all_npts(j)      = input.params->param_grid[j].size();
                            if (sub_npts(j) <= 0)
                            {
                                skip_span = true;
                                break;
                            }
                        }
                        if (skip_span)
                            continue;

                        VolIterator param_iter(sub_npts, sub_starts, all_npts);
#ifdef MFA_DEBUG_ADAPTIVE
                        dbg_nspans++;
#endif
#if defined(MFA_OVERLAYS) && defined(MFA_DECODE_BOX)
                        // decode the points of the span with per-span basis tables (see MFA_DECODE_BOX in mfa.hpp)
                        thread_local typename Decoder<T>::TmeshBox box;
                        bool use_box = param_iter.tot_iters() >= MFA_DECODE_BOX_MIN_PTS;
                        if (use_box)
                            decoder.TmeshBoxSetup(box, input.params->param_grid, sub_starts, sub_npts);
#endif

                        // iterate over input domain points
                        while (!param_iter.done())
                        {
                            param_iter.idx_ijk(param_iter.cur_iter(), param_ijk);    // ijk of current input point

                            // parameters of current input point
                            for (auto j = 0; j < dom_dim; j++)
                                param(j) = input.params->param_grid[j][param_ijk(j)];

                            // decode the point
#if defined(MFA_OVERLAYS) && defined(MFA_DECODE_BOX)
                            if (use_box)
                                decoder.VolPt_tmesh_box(box, param_ijk, param, cpt);
                            else
                                decoder.VolPt_tmesh(param, cpt);
#elif defined(MFA_TMESH) || defined(MFA_OVERLAYS)
                            decoder.VolPt_tmesh(param, cpt);
#else
                            if (saved_basis)
                                decoder.VolPt_saved_basis(param_ijk, param, cpt, decode_info, t);
                            else
                                decoder.VolPt(param, cpt, decode_info, t);
#endif      // MFA_TMESH || MFA_OVERLAYS

                            // error between decoded point and input point
                            size_t dom_idx = dom_iter.ijk_idx(param_ijk);
                            T max_abs_err   = 0.0;                              // max over dims. of one point of absolute error
                            T max_norm_err  = 0.0;                              // max over dims. of one point of normalized error
                            for (auto j = 0; j < mfa_data.max_dim - mfa_data.min_dim + 1; j++)
                            {
                                T abs_err       = fabs(cpt(j) - input.domain(dom_idx, mfa_data.min_dim + j));
                                T norm_err      = abs_err / extents(mfa_data.min_dim + j);
                                max_abs_err     = std::max(abs_err, max_abs_err);
                                max_norm_err    = std::max(norm_err, max_norm_err);
                                thread_error_stats.local().max_abs_err      = std::max(max_abs_err, thread_error_stats.local().max_abs_err);
                                thread_error_stats.local().max_norm_err     = std::max(max_norm_err, thread_error_stats.local().max_norm_err);
                                thread_error_stats.local().sum_sq_abs_errs  += max_abs_err * max_abs_err;
                                thread_error_stats.local().sum_sq_norm_errs += max_norm_err * max_norm_err;
                            }

                            if (max_norm_err > err_limit)                       // assumes err_limit is normalized
                            {
                                if (valid_split_span_local_all_dims(span_ijk, t, new_knot_idx, new_knot_val))      // splitting span will have input points
                                {
                                    // record new knot to be inserted
                                    for (auto j = 0; j < dom_dim; j++)
                                    {
                                        thread_new_knot_idxs.local()[j].push_back(new_knot_idx[j]);
                                        thread_new_knots.local()[j].push_back(new_knot_val[j]);
                                    }
                                    thread_parent_tensor_idxs.local().push_back(tidx);
                                    retval      = false;
#ifdef MFA_DEBUG_ADAPTIVE
                                    dbg_nbad++;
                                    dbg_nsplit++;
#endif
                                }
                                else
                                {
                                    record_dropped(max_norm_err);
#ifdef MFA_DEBUG_ADAPTIVE
                                    dbg_record(span_ijk, t, tidx, max_norm_err);
#endif
                                }
                                break;
                            }

                            param_iter.incr_iter();
                        }   // iterator over domain input points in a knot span
                    }   // for k
                }, ap); // parallel for all knot spans

                // combine thread-safe error_stats
                thread_error_stats.combine_each([&](const ErrorStats<T>& err)
                {
                    error_stats.max_abs_err         = std::max(error_stats.max_abs_err, err.max_abs_err);
                    error_stats.max_norm_err        = std::max(error_stats.max_norm_err, err.max_norm_err);
                    error_stats.sum_sq_abs_errs     += err.sum_sq_abs_errs;
                    error_stats.sum_sq_norm_errs    += err.sum_sq_norm_errs;
                });

                // combine thread-safe new_knot_idxs, new_knots, parent_idxs
                thread_new_knot_idxs.combine_each([&](const vector<vector<KnotIdx>>& knot_idxs)
                {
                    for (auto j = 0; j < dom_dim; j++)
                        for (auto k = 0; k < knot_idxs[j].size(); k++)
                            new_knot_idxs[j].push_back(knot_idxs[j][k]);
                });
                thread_new_knots.combine_each([&](const vector<vector<T>>& knot_vals)
                {
                    for (auto j = 0; j < dom_dim; j++)
                        for (auto k = 0; k < knot_vals[j].size(); k++)
                            new_knots[j].push_back(knot_vals[j][k]);
                });
                thread_parent_tensor_idxs.combine_each([&](const vector<TensorIdx>& parent_idxs)
                {
                    // debug
//                     fmt::print(stderr, "parent_tensor_idxs.size() = {}\n", parent_tensor_idxs.size());

                    for (auto k = 0; k < parent_idxs.size(); k++)
                    {
                        parent_tensor_idxs.push_back(parent_idxs[k]);
                        retval      = false;
                    }
                });

#else               // serial version

                // iterate over knot spans
                while (!span_iter.done())
                {
                    span_iter.idx_ijk(span_iter.cur_iter(), span_ijk);

                    // convert span to knot index (left edge of span) in the current tensor
                    vector<KnotIdx> knot(dom_dim);
                    for (auto k = 0; k < dom_dim; k++)
                        knot[k] = t.knot_idxs[k][span_ijk(k)];

                    // check if knot corresponding to span is inside an already scheduled new tensor; if so, skip the span
                    bool skip_span = false;
                    for (auto i = 0; i < new_tensors.size(); i++)
                    {
                        auto& t1 = new_tensors[i];
                        if (tmesh.in(knot, t1.knot_mins, t1.knot_maxs))
                        {
                            skip_span = true;
                            break;
                        }
                    }
                    if (skip_span)
                    {
                        span_iter.incr_iter();
                        continue;
                    }

                    // setup vol iterator over parameters inside of current knot span
                    for (auto j = 0; j < dom_dim; j++)
                    {
                        KnotIdx min_knot_idx    = t.knot_idxs[j][span_ijk(j)];                      // knot idx at start of span
                        KnotIdx max_knot_idx    = t.knot_idxs[j][span_ijk(j) + 1];                  // knot idx at end of span
                        ParamIdx min_param_idx  = all_knot_param_idxs[j][min_knot_idx];             // first point in span
                        ParamIdx end_param_idx  = all_knot_param_idxs[j][max_knot_idx];             // one past last point in span
                        if (end_param_idx == input.params->param_grid[j].size() - 1)                // last span includes param 1.0
                            end_param_idx++;

                        sub_npts(j)     = end_param_idx - min_param_idx;
                        sub_starts(j)   = min_param_idx;
                        all_npts(j)     = input.params->param_grid[j].size();
                        if (sub_npts(j) <= 0)
                        {
                            skip_span = true;
                            break;
                        }
                    }
                    if (skip_span)
                    {
                        span_iter.incr_iter();
                        continue;
                    }

                    VolIterator param_iter(sub_npts, sub_starts, all_npts);
#ifdef MFA_DEBUG_ADAPTIVE
                        dbg_nspans++;
#endif
#if defined(MFA_OVERLAYS) && defined(MFA_DECODE_BOX)
                    // decode the points of the span with per-span basis tables (see MFA_DECODE_BOX in mfa.hpp)
                    bool use_box = param_iter.tot_iters() >= MFA_DECODE_BOX_MIN_PTS;
                    if (use_box)
                        decoder.TmeshBoxSetup(box, input.params->param_grid, sub_starts, sub_npts);
#endif

                    // iterate over input domain points
                    while (!param_iter.done())
                    {
                        param_iter.idx_ijk(param_iter.cur_iter(), param_ijk);

                        // parameters of the current input point
                        for (auto j = 0; j < dom_dim; j++)
                            param(j) = input.params->param_grid[j][param_ijk(j)];

                        // decode the point
#if defined(MFA_OVERLAYS) && defined(MFA_DECODE_BOX)
                        if (use_box)
                            decoder.VolPt_tmesh_box(box, param_ijk, param, cpt);
                        else
                            decoder.VolPt_tmesh(param, cpt);
#elif defined(MFA_TMESH) || defined(MFA_OVERLAYS)
                        decoder.VolPt_tmesh(param, cpt);
#else
                        if (saved_basis)
                            decoder.VolPt_saved_basis(param_ijk, param, cpt, decode_info, t);
                        else
                            decoder.VolPt(param, cpt, decode_info, t);
#endif      // MFA_TMESH || MFA_OVERLAYS

                        // error between decoded point and input point
                        size_t dom_idx = dom_iter.ijk_idx(param_ijk);
                        T max_abs_err   = 0.0;                    // max over dims. of one point of absolute error
                        T max_norm_err  = 0.0;                    // max over dims. of one point of normalized error
                        for (auto j = 0; j < mfa_data.max_dim - mfa_data.min_dim + 1; j++)
                        {
                            T abs_err       = fabs(cpt(j) - input.domain(dom_idx, mfa_data.min_dim + j));
                            T norm_err      = abs_err / extents(mfa_data.min_dim + j);
                            max_abs_err     = std::max(abs_err, max_abs_err);
                            max_norm_err    = std::max(norm_err, max_norm_err);
                            error_stats.max_abs_err         = std::max(max_abs_err, error_stats.max_abs_err);
                            error_stats.max_norm_err        = std::max(max_norm_err, error_stats.max_norm_err);
                            error_stats.sum_sq_abs_errs     += max_abs_err * max_abs_err;
                            error_stats.sum_sq_norm_errs    += max_norm_err * max_norm_err;
                        }

                        if (max_norm_err > err_limit)               // assumes err_limit is normalized
                        {
                            if (valid_split_span_local_all_dims(span_ijk, t, new_knot_idx, new_knot_val))      // splitting span will have input points
                            {
                                // record new knot to be inserted
                                for (auto j = 0; j < dom_dim; j++)
                                {
                                    new_knot_idxs[j].push_back(new_knot_idx[j]);
                                    new_knots[j].push_back(new_knot_val[j]);
                                }
                                parent_tensor_idxs.push_back(tidx);
                                retval      = false;
#ifdef MFA_DEBUG_ADAPTIVE
                                dbg_nbad++;
                                dbg_nsplit++;
#endif
                            }
                            else
                            {
                                record_dropped(max_norm_err);
#ifdef MFA_DEBUG_ADAPTIVE
                                dbg_record(span_ijk, t, tidx, max_norm_err);
#endif
                            }
                            break;
                        }

                        param_iter.incr_iter();
                    }   // iterator over domain points in a knot span

                    span_iter.incr_iter();
                }   // iterator over knot spans

#endif              // TBB or serial

                t.done = true;
            }   // for all tensors

            if (ndropped.load())
            {
                fmt::print(stderr, "WARNING: AllErrorSpans level {}: {} knot spans with error > limit {:.3e} cannot be split further "
                        "(already at input point resolution) and are dropped from refinement\n",
                        parent_level, ndropped.load(), err_limit);
                fmt::print(stderr, "         max normalized error in dropped spans = {:.4e}\n", max_dropped_err);
            }

#ifdef MFA_DEBUG_ADAPTIVE
            fmt::print(stderr, "\n[DEBUG_ADAPTIVE] AllErrorSpans level {}: spans checked {} bad {} split {} refused {} "
                    "(refused but splittable in some dim: {})\n",
                    parent_level, dbg_nspans.load(), dbg_nbad.load(), dbg_nsplit.load(), dbg_nrefused.load(),
                    dbg_nsplittable_other.load());
            for (auto j = 0; j < std::min((int)dom_dim, 2); j++)
                fmt::print(stderr, "[DEBUG_ADAPTIVE]   refused dim {}: new {} existing {} few_pts {} empty {}\n", j,
                        dbg_ncodes[j][MFA_SPLIT_NEW].load(), dbg_ncodes[j][MFA_SPLIT_EXISTING].load(),
                        dbg_ncodes[j][MFA_SPLIT_FEW_PTS].load(), dbg_ncodes[j][MFA_SPLIT_EMPTY].load());
            fmt::print(stderr, "[DEBUG_ADAPTIVE]   checked max norm err {:.4e}; max refused err {:.4e} in tensor {} span knot idx [{}] npts [{}]\n",
                    error_stats.max_norm_err, dbg_max_refused_err, dbg_worst_tidx,
                    fmt::join(dbg_worst_span, ","), fmt::join(dbg_worst_npts, ","));
#endif

            return retval;
        }

        // checks whether knot span can be split (input point exists in resulting split)
        // knot span is the span in the local tensor knot_idxs, not the global all_knot_idxs
        // by default, splits per dimension: returns true if the span can be split in at least one dim;
        // dims that cannot be split keep the existing knot at the span start
        // with MFA_SPLIT_ALL_DIMS_ONLY defined, returns true only if the span can be split in all dims
        // new_knot_idx and new_knot_val allocated by caller, size not checked here
        bool valid_split_span_local_all_dims(
                VectorXi&               span,           // indices of (local) knot span in all dims
                TensorProduct<T>&       t,              // current tensor
                vector<KnotIdx>&        new_knot_idx,   // (output) index of new knot in all dims of all_knots
                vector<T>&              new_knot_val)   // (output) value of new knot in all dims
        {
#ifdef MFA_SPLIT_ALL_DIMS_ONLY
            // original behavior: refuse the split if any dimension cannot be split
            for (auto k = 0; k < dom_dim; k++)
            {
                if (split_span_dim(k, span, t, new_knot_idx, new_knot_val) >= MFA_SPLIT_FEW_PTS)
                    return false;
            }
            return true;
#else
            // split the dimensions that can be split; in dimensions that cannot be split
            // (e.g., already at the resolution of the input points), keep the existing knot at the span start
            // (split_span_dim sets new_knot_idx, new_knot_val to the span start in that case)
            bool any_valid = false;
            for (auto k = 0; k < dom_dim; k++)
            {
                if (split_span_dim(k, span, t, new_knot_idx, new_knot_val) < MFA_SPLIT_FEW_PTS)
                    any_valid = true;
            }
#ifdef MFA_SPLIT_NEIGHBOR
            // if no dimension of the span can be split (span already at the resolution of the input points),
            // split the nearest neighboring span in the same tensor within the support of the basis functions (p spans)
            // that can be split, so that more degrees of freedom are added near the error
            if (!any_valid)
            {
                VectorXi nbr = span;
                for (auto k = 0; k < dom_dim; k++)
                {
                    for (int d = 1; d <= mfa_data.p(k) && !any_valid; d++)
                    {
                        for (int sgn = -1; sgn <= 1 && !any_valid; sgn += 2)
                        {
                            int s = span(k) + sgn * d;
                            if (s < 0 || s + 1 >= t.knot_idxs[k].size())
                                continue;
                            nbr(k) = s;
                            if (split_span_dim(k, nbr, t, new_knot_idx, new_knot_val) < MFA_SPLIT_FEW_PTS)
                                any_valid = true;
                        }
                    }
                    if (!any_valid)                                 // restore this dim and try the next one
                    {
                        nbr(k) = span(k);
                        split_span_dim(k, span, t, new_knot_idx, new_knot_val);
                    }
                    else
                        break;
                }
            }
#endif
            return any_valid;
#endif
        }

        // checks whether knot span can be split in one dimension
        // returns one of the MFA_SPLIT_* codes; codes >= MFA_SPLIT_FEW_PTS mean the split is invalid
        // new_knot_idx[k] and new_knot_val[k] are set (to the current span start if invalid)
        int split_span_dim(
                int                     k,              // dimension
                const VectorXi&         span,           // indices of (local) knot span in all dims
                const TensorProduct<T>& t,              // current tensor
                vector<KnotIdx>&        new_knot_idx,   // (output) index of new knot in all dims of all_knots
                vector<T>&              new_knot_val)   // (output) value of new knot in all dims
        {
            // typing shortcuts
            Tmesh<T>&                   tmesh                   = mfa_data.tmesh;
            vector<vector<T>>&          all_knots               = tmesh.all_knots;
            vector<vector<ParamIdx>>&   all_knot_param_idxs     = tmesh.all_knot_param_idxs;

            {
                KnotIdx cur_span    = t.knot_idxs[k][span(k)];
                KnotIdx next_span   = t.knot_idxs[k][span(k) + 1];

                // current span must contain at least two input points
                size_t low_idx  = all_knot_param_idxs[k][cur_span];
                size_t high_idx = all_knot_param_idxs[k][next_span];

                if (high_idx - low_idx < 2)
                {
                    new_knot_idx[k] = cur_span;
                    new_knot_val[k] = all_knots[k][cur_span];
                    return MFA_SPLIT_FEW_PTS;
                }

                bool split_span;
                // check if an existing knot already splits the span (at a deeper level of refinement)
                // if so, use it
                if (next_span - cur_span > 1)
                {
                    new_knot_idx[k] = (next_span + cur_span) / 2;
                    new_knot_val[k] = all_knots[k][new_knot_idx[k]];
                    split_span = false;
                }

                // otherwise insert a new knot
                else
                {
                    // new knot value would is the midpoint of the span
                    new_knot_val[k] = (all_knots[k][cur_span] + all_knots[k][next_span]) / 2.0;
                    // new knot index found by keeping all_knots sorted by knot value
                    new_knot_idx[k] = cur_span;
                    int i = cur_span;
                    while (new_knot_val[k] > all_knots[k][i])
                        new_knot_idx[k] = ++i;
                    split_span = true;
                }

                // if the current span were to be split, check whether the resulting spans will have an input point
                if (split_span)
                {
                    ParamIdx param_idx  = low_idx;
                    while (input.params->param_grid[k][param_idx] < new_knot_val[k])
                        param_idx++;

                    // check spans of immediate neighboring knots for input points
                    // so that every span at the finest level always has input
                    low_idx     = all_knot_param_idxs[k][new_knot_idx[k] - 1];
                    high_idx    = all_knot_param_idxs[k][new_knot_idx[k]];

                    if (param_idx - low_idx == 0 || high_idx - param_idx == 0)
                    {
                        new_knot_idx[k] = cur_span;
                        new_knot_val[k] = all_knots[k][cur_span];
                        return MFA_SPLIT_EMPTY;
                    }
                    return MFA_SPLIT_NEW;
                }
                return MFA_SPLIT_EXISTING;
            }
        }

    };
}

#endif
