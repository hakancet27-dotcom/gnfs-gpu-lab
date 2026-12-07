/**
 * @file ropt_stage2.c
 * Root sieve.
 */


#include "cado.h" // IWYU pragma: keep

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include <gmp.h>

#include "auxiliary.hpp"  // print_poly_fg
#include "mpz_poly.h"
#include "ropt_arith.hpp" // compute_fuv_mp
#include "ropt_param.h"    // SUP_ALPHA
#include "ropt_stage2.hpp"
#include "ropt_str.hpp"    // ropt_s2param_t
#include "ropt_tree.h"  // node ...
#include "size_optimization.hpp"
#include "timing.h"             // for milliseconds
#include <mutex>
#include "gpu_ropt_murphy.h"
#include "murphyE.hpp"
#include "polyselect_norms.hpp"
#include "polyselect_alpha.h"
#include "rootfinder.h"

//#define TIMING_ROPT_STAGE2
/**
 * Print sieve array for debugging.
 */
#if 0
void
print_sievearray ( double **A,
                   long A0,
                   long A1,
                   long B0,
                   long B1,
                   unsigned long K_ST,
                   unsigned long J_ST,
                   unsigned long MOD )
{
  long i, j;

  for (i = 0; i < B1 - B0 + 1; i ++) {
    for (j = 0; j < A1 - A0 + 1; j ++) {
      if (j % 16 == 0) {
        printf ("\n");
        printf ("[%3ld*%lu+%lu, %4ld*%lu+%lu]=[%4ld, %4ld]: ",
                i + B0, MOD, K_ST, j + A0, MOD,
                J_ST, (i + B0)*MOD+K_ST, (j + A0)*MOD+J_ST);
      }
      if (j % 4 == 0)
        printf (" ");
      printf ("%1.1f ", A[i][j]);
    }
    printf ("\n");
  }
  printf ("\n");
}
#endif


/**
 * Init the sieve array.
 */
static inline void
sievearray_init ( sievearray_t sievearray,
                  unsigned int i,
                  unsigned int j )
{
  /* sage: sum ([p/(p^2-1)*log(p) for p in prime_range(200)])
     4.2774597204802731 */
  float tmpf = SUP_ALPHA;
  int16_t tmpu = (int16_t) ceil (tmpf * 1000.0);
  unsigned long len = i * j, k;

  /* allocate matrix A. */
  sievearray->len_i = i;
  sievearray->len_j = j;
  sievearray->array = (int16_t *) malloc ( len * sizeof (int16_t) );

  if ( sievearray->array != NULL ) {
    for (k = 0; k < len; k++)
      sievearray->array[k] = tmpu;
  }
  else {
    fprintf(stderr, "Error, cannot allocate memory in %s\n", __func__);
    exit (1);
  }
}


/**
 * Re-set sieve array.
 */
static inline void
sievearray_reset ( sievearray_t sievearray )
{
  float tmpf = SUP_ALPHA;
  int16_t tmpu = (int16_t) ceil (tmpf * 1000.0);
  unsigned long k, len = sievearray->len_i * sievearray->len_j;

  if (sievearray->array != NULL) {
    for (k = 0; k < len; k++)
      sievearray->array[k] = tmpu;
  }
  else {
    fprintf (stderr, "Error, null memory in %s.\n", __func__);
    exit (1);
  }
}


/**
 * Free sieve array.
 */
static inline void
sievearray_free ( sievearray_t sievearray )
{
  free (sievearray->array);
}


/**
 * Root sieve on ARRAY along the j-line.
 */
static inline long
rootsieve_run_line ( int16_t *sa,
                     long j_bound,
                     long j,
                     unsigned int pe,
                     int16_t sub )
{
  long pel = (long) pe;

  /* bounding j with B0 < tmp + p*j < B1 */
  while ( j <= j_bound ) {
    sa[j] = sa[j] - sub;
    j += pel;
  }
  return j;
}


/**
 * Compute the indices for some special cases
 * Note that pl < pe
 */
static inline long
rootsieve_run_multroot_lift_idx ( unsigned int v,
                                  long Bmin,
                                  mpz_srcptr B,
                                  mpz_srcptr MOD,
                                  unsigned int pl,
                                  unsigned int pe )
{
  if (pl >= pe) {
    fprintf ( stderr, "Non-invertible element in "
              "rootsieve_run_multroot_lift_idx().\n" );
    exit(1);
  }
  /* findthe val_p (MOD), which must be < e */
  unsigned int a, b, c;
  long j_idx;

  /* (B-v)/p^l + (MOD/p^l)*k = 0 (mod p^{e-l})
     Note (B-v)/p^l is exact due to our constructions. */
  a = (unsigned int) mpz_fdiv_ui (B, pe);
  a = (a + pe - v) / pl; // +pe ensure it is positive
  b = (unsigned int) mpz_fdiv_ui (MOD, pe);
  b = b /pl;
  pl = pe / pl;  // it is now p^{e-l}
  c = (unsigned int) solve_lineq (a, b, 0, pl);
  j_idx = (long) ceil (((double) Bmin - (double) c) / (double) pl)
    * (long) pl + (long) c;
  j_idx = ab2ij (Bmin, j_idx);
  return j_idx;
}


#define DEBUG_MULTROOT_LIFT 0
/**
 * rootsieve_run_multroot_lift for the multiple root. Since we are
 * sure that level 1 node only contains one multiple root
 * r, we don't need to (and can't, otherwise, may count
 * repeatedly) consider single root at all.
 */
static inline void
rootsieve_run_multroot_lift ( node *currnode,
                              sievearray_t sa,
                              unsigned int *f_ui,
                              unsigned int *g_ui,
                              unsigned int *fuv_ui,
                              int d,
                              ropt_s2param const & s2param,
                              unsigned int p,
                              unsigned int max_e,
                              unsigned int curr_e,
                              int16_t sub )
{
  /* recursion end */
  if (currnode == NULL || curr_e > max_e || sub == 0)
    return;

  /* variables */
  int16_t subtmp;
  unsigned int i, j, k, nroots, pe, pl, pem1, fr, gr, step;
  node *tmpnode = NULL, *tmpnode2 = NULL;
  long i_idx, j_idx;

  /* compute p^e */
  pe = pem1 = 1;
  for (k = 0; k < curr_e - 1; k ++)
    pem1 = pem1 * p;
  pe = pem1 * p;

  /* val of p in MOD */
  pl = p;
  while (mpz_divisible_ui_p(s2param.MOD, pl) != 0) {
    pl *= p;
  }
  pl /= p;

  /* loop until all siblings are checked. */
  while ( currnode != NULL ) {

    /* loop all (lifted multiple) roots */
    for (nroots = 0; nroots < currnode->nr; nroots++) {

      /* compute g(r) */
      gr = eval_poly_ui_mod (g_ui, 1, currnode->r[nroots], pe);
      if (gr % p == 0)
        continue;

      /* compute f_uv(x) and then evaluate it at r. */
      compute_fuv_ui ( fuv_ui, f_ui, g_ui, d, 
                       currnode->u, currnode->v, pe );
      fr = eval_poly_ui_mod (fuv_ui, d, currnode->r[nroots], pe);
      fr = fr / pem1;

      /* solve on fr + gr*x = 0 (mod p), where x = uu*r + vv. */
      fr = (unsigned int) solve_lineq (fr, gr, 0, p); //fr = fr % p;

      /* solve (i, j) in  fr = i*r + j (mod p).
         - if r is not invertible, loop i with fixed j;
         - otherwise, loop j to solve i. */
      if (currnode->r[nroots] % p == 0) {

        for (i = 0; i < p; i ++) {

          /* if p|MOD and current pe|MOD:
             B + MOD*k = v (mod pe), so B = v (mod pe)
             A + MOD*k = u (mod pe), so A = u (mod pe)
             otherwise, no need to record this (u, v) at all. */
          if (mpz_divisible_ui_p (s2param.MOD, p) != 0) {
            if (mpz_divisible_ui_p (s2param.MOD, pe) != 0) {
              if ( mpz_fdiv_ui (s2param.B, pe) !=
                   (currnode->v + fr * pem1) ||
                   mpz_fdiv_ui (s2param.A, pe) !=
                   (currnode->u + i * pem1) )
              {
#if DEBUG_MULTROOT_LIFT
                fprintf ( stderr, "skip found (%u, %u) in level %u.\n",
                          currnode->u + i * pem1,
                          currnode->v + fr * pem1,
                          curr_e );
#endif
                continue;
              }
            }
          }

          /* r is a multiple root, add r + k * p^{e-1}. */
          for (k = 0; k < p; k ++) {

#if DEBUG_MULTROOT_LIFT
            fprintf ( stderr, "level %u, (%u, %u), r: %u\n",
                      curr_e,
                      currnode->u + i * pem1,
                      currnode->v + fr * pem1,
                      currnode->r[nroots] + k * pem1 );
#endif

            insert_node ( currnode, &tmpnode,
                          currnode->u + i * pem1,
                          currnode->v + fr * pem1,
                          currnode->r[nroots] + k * pem1,
                          curr_e, p, pe, 0 );
          }

          /* r is a multiple root, add r + k * p^{e-1}. */
          for (k = 0; k < p; k ++) {
            insert_node ( currnode, &tmpnode, currnode->u + pem1 * i,
                          currnode->v + pem1 * fr,
                          currnode->r[nroots] + k * pem1,
                          curr_e, p, pe, 2 );
          }
        }
      }
      /* p -|- (currnode->r[nroots]), loop j to solve i. */
      else {
        for (j = 0; j < p; j ++) {

          /* given j, solve i in  fr = i*r + j (mod p). */
          i = solve_lineq (j, currnode->r[nroots], fr, p);

          /* if p|MOD and current pe|MOD:
             B + MOD*k = v (mod pe), so B = v (mod pe)
             A + MOD*k = u (mod pe), so A = u (mod pe)
             otherwise, no need to record this (u, v) at all. */
          if (mpz_divisible_ui_p (s2param.MOD, p) != 0) {
            if (mpz_divisible_ui_p (s2param.MOD, pe) != 0) {
              if ( mpz_fdiv_ui (s2param.B, pe) !=
                   (currnode->v + j * pem1) ||
                   mpz_fdiv_ui (s2param.A, pe) !=
                   (currnode->u + i * pem1) )
              {
#if DEBUG_MULTROOT_LIFT
                fprintf ( stderr, "skip found (%u, %u) in level %u.\n",
                          currnode->u + i * pem1,
                          currnode->v + fr * pem1,
                          curr_e );
#endif
                continue;
              }
            }
          }

          /* r is a multiple root, add r + k * p^{e-1}. */
          for (k = 0; k < p; k ++) {
#if DEBUG_MULTROOT_LIFT
            fprintf ( stderr, "level %u, (%u, %u), r: %u\n",
                      curr_e, currnode->u + i * pem1,
                      currnode->v + j * pem1,
                      currnode->r[nroots] + k * pem1 );
#endif
            insert_node ( currnode, &tmpnode, currnode->u + pem1 * i,
                          currnode->v + pem1 * j,
                          currnode->r[nroots] + k * pem1,
                          curr_e, p, pe, 2 );
          }
        }
      }
    }  // next root of current (u, v)

    /* recursieve to next level, curr_e + 1 */
    rootsieve_run_multroot_lift ( currnode->firstchild,
                                  sa,
                                  f_ui,
                                  g_ui,
                                  fuv_ui,
                                  d,
                                  s2param,
                                  p,
                                  max_e,
                                  curr_e + 1,
                                  sub );

    /* we are in the second level from bottom, consider all
       children of this node (bottom nodes) and sieve */
    if (curr_e == max_e) {

      tmpnode = currnode->firstchild;

      while (tmpnode != NULL) {

        /* p|MOD, the inverse doesn't exist */
        if (mpz_divisible_ui_p (s2param.MOD, p) != 0) {

          /* This shouldn't be called since we didn't record them
             during the lift. Only for safty purpose. */
          if (mpz_divisible_ui_p (s2param.MOD, pe) != 0) {
            tmpnode2 = tmpnode;
            tmpnode = tmpnode->nextsibling;
#if DEBUG_MULTROOT_LIFT
            fprintf (stderr, "deleting bottomnode (%u, %u) with %u "
                     "roots in level %u.\n",
                     tmpnode2->u, tmpnode2->v, tmpnode2->nr, curr_e);
#endif
            free_node (&tmpnode2);
            continue;
          }
          /* If current pe-|-MOD, then in B + MOD*x = v (mod pe),
             it is still possible to solve such x. */
          else {
            j_idx = rootsieve_run_multroot_lift_idx
              ( tmpnode->v, s2param.Bmin,
                s2param.B, s2param.MOD, pl, pe );

            i_idx = rootsieve_run_multroot_lift_idx
              ( tmpnode->u, s2param.Amin,
                s2param.A, s2param.MOD, pl, pe );
            step = pe / pl;
          }
        }
        /* p-|-MOD, the inverse exists */
        else {
          j_idx = uv2ij_mod (s2param.B, s2param.Bmin,
                             s2param.MOD, tmpnode->v, pe);
          i_idx = uv2ij_mod (s2param.A, s2param.Amin,
                             s2param.MOD, tmpnode->u, pe);
          step = pe;
        }

        /* be careful about this */
        subtmp = (int16_t) ceil ( (double) sub / (double) pem1
                                  * tmpnode->nr );

        /* For each i block */
        long old_j = j_idx;
        while (i_idx < (long) sa->len_i) {
          j_idx = old_j;
          rootsieve_run_line ( sa->array,
                               i_idx * sa->len_j + sa->len_j - 1,
                               i_idx * sa->len_j + j_idx,
                               step,
                               subtmp );
          i_idx += step;
        }

        tmpnode2 = tmpnode;
        tmpnode = tmpnode->nextsibling;

#if DEBUG_MULTROOT_LIFT
        fprintf ( stderr, "deleting bottomnode (%u, %u) with %u "
                  "roots in level %u AND ",
                  tmpnode2->u, tmpnode2->v, tmpnode2->nr, curr_e );
        fprintf ( stderr, "sieving bottomnode %d in steps %u.\n",
                  subtmp, step ); // pe
#endif

        free_node (&tmpnode2);
      }
    }

    /* delete current node and move to next sibling. */
    tmpnode = currnode;
    currnode = currnode->nextsibling;
    if (currnode != NULL)
      (currnode->parent)->firstchild = currnode;

    /* p|MOD, the inverse doesn't exist */
    if (mpz_divisible_ui_p (s2param.MOD, p) != 0) {

      /* This shouldn't be called since we didn't record them
         during the lift. Only for safty purpose. */
      if (mpz_divisible_ui_p (s2param.MOD, pem1) != 0) {
#if DEBUG_MULTROOT_LIFT
        fprintf (stderr, "deleting (%u, %u) with %u roots in level %u.\n",
                 tmpnode->u, tmpnode->v, tmpnode->nr, curr_e - 1);
#endif
        free_node (&tmpnode);
        continue;
      }
      /* If current pem1-|-MOD, then in B + MOD*x = v (mod pem1),
         it is still possible to solve such x. */
      else {
        j_idx = rootsieve_run_multroot_lift_idx
          ( tmpnode->v, s2param.Bmin,
            s2param.B, s2param.MOD, pl, pem1 );
        i_idx = rootsieve_run_multroot_lift_idx
          ( tmpnode->u, s2param.Amin,
            s2param.A, s2param.MOD, pl, pem1 );
        step = pem1 / pl;
      }
    }
    /* p-|-MOD, the inverse exists */
    else {
      j_idx = uv2ij_mod (s2param.B, s2param.Bmin,
                         s2param.MOD, tmpnode->v, pem1);
      i_idx = uv2ij_mod (s2param.A, s2param.Amin,
                         s2param.MOD, tmpnode->u, pem1);
      step = pem1;
    }

    /* be careful about this */
    subtmp = (int16_t) ceil ( (double) sub / (double) pem1 *
                              (double) p  * tmpnode->nr );

    /* For each i block */
    long old_j = j_idx;
    while (i_idx < (long) sa->len_i) {

      j_idx = old_j;
      rootsieve_run_line ( sa->array,
                           i_idx * sa->len_j + sa->len_j - 1,
                           i_idx * sa->len_j + j_idx,
                           step, subtmp );
      i_idx += step;
    }

#if DEBUG_MULTROOT_LIFT
    fprintf (stderr, "deleting (%u, %u) with %u roots in level %u AND ",
             tmpnode->u, tmpnode->v, tmpnode->nr, curr_e - 1);
    fprintf (stderr, "sieving %d in steps %u.\n", subtmp, step); //pem1
#endif

    free_node (&tmpnode);
  }
}


/**
 * For multiple root r of the (i, j) (mod p).
 */
static inline void
rootsieve_run_multroot ( sievearray_t sa,
                         ropt_poly const & rs,
                         ropt_s2param const & s2param,
                         unsigned int u,
                         unsigned int i,
                         long j,
                         unsigned int r,
                         unsigned int p,
                         unsigned int e,
                         int16_t sub )
{
  /* sieve f(r) + ((u+i*p)*r + (B + MOD * (j+k*p)))*g(r) for i, k,
     we sieve (mod p) case in the beginning since r would
     be a multiple root for all (j + k*p).
     In the rootsieve_v(), it must be that
     roottype_flag = 1, e = 1; We can sieve starting from j.
     Note if roottype_flag = 2, e must > 1. We are not here. */
  if (e <= 1) {

    /* i is kept the same, next_i denotes the u-dim sieve */
    unsigned int next_i = i;
    long old_j = j;

    /* For each i block */
    while (next_i < sa->len_i) {

      j = old_j;
      rootsieve_run_line ( sa->array,
                           next_i * sa->len_j + sa->len_j - 1,
                           next_i * sa->len_j + j, p, sub );
      next_i += p;
    }
    return;
  }

  /* some variables */
  unsigned int v, pe, *f_ui, *g_ui, *fuv_ui;
  mpz_t tmpz;

  mpz_init_set_ui (tmpz, 0UL);

  /* compute p^e */
  pe = 1;
  for (v = 0; v < e ; v ++)
    pe = pe * p;

  int d = mpz_poly_degree(rs.cpoly[1]);

  /* use s.p instead of m.p */
  f_ui = (unsigned int*) malloc ((d + 1) * sizeof (unsigned int));
  fuv_ui = (unsigned int*) malloc ((d + 1) * sizeof (unsigned int));
  g_ui = (unsigned int*) malloc ((2) * sizeof (unsigned int));
  if ((f_ui == NULL) || (g_ui == NULL) || (fuv_ui == NULL)) {
    fprintf(stderr, "Error, cannot allocate memory in %s\n", __func__);
    exit (1);
  }
  reduce_poly_uint (f_ui, rs.cpoly[1], pe);
  reduce_poly_uint (g_ui, rs.cpoly[0], pe);

  /* j -> v (mod p) */
  ij2uv (s2param.B, s2param.MOD, s2param.Bmin, j, tmpz);
  v = (unsigned int) mpz_fdiv_ui (tmpz, p);
  // v = (unsigned int) ( (tmp >= 0) ? tmp : tmp + (int) p );

#if DEBUG_MULTROOT_LIFT
  fprintf (stderr, "\n f(%u) + ( %u * %u + %u ) * g(%u) = 0 (mod %u)\n",
           r, u, r, v, r, p);
#endif

  /* we've already known that r is a multiple root for f_{u, v}. */
  node *tmpnode, *root;
  new_tree (&root);
  root = new_node ();
  insert_node (root, &tmpnode, u, v, r, 1, p, p, 2);

  /* lift to higher p^e */
  rootsieve_run_multroot_lift ( root->firstchild, sa, f_ui, g_ui,
                                fuv_ui, d, s2param, p,
                                e, 2, sub );

  /* free, either root itself or root with a level 1 node.
     Note, if e>1, freeing will be done in the lift function;
     However, if e=1, we need to manaully free root->firstchild. */
  free_node (&root);
  tmpnode = NULL;

  free (f_ui);
  free (fuv_ui);
  free (g_ui);
  mpz_clear (tmpz);
}


#define DEBUG_ROOTSIEVE_UV_ONEBLOCK 0


/**
 * Root sieve for f + u*x*g(x) + v*g(x)
 */
static inline void
rootsieve_one_block ( sievearray_t sa,
                      ropt_poly const & poly,
                      ropt_s2param const & s2param )
{
  char *roottype_flag;
  unsigned int p, r, u, v, k, np, nbb, max_e, totnbb, fr_ui, gr_ui, pe = 1;
  int16_t *subsgl, *submul;
  long i, bblock_size, i_idx, *j_idx, *j_idx_i0;
  float subf;
  mpz_t tmp;

  mpz_init (tmp);
  subsgl = (int16_t *) malloc (s2param.len_p_rs * sizeof(int16_t));
  submul = (int16_t *) malloc (s2param.len_p_rs * sizeof(int16_t));
  j_idx = (long *) malloc (ropt_primes[s2param.len_p_rs] * sizeof(long));
  j_idx_i0 = (long *) malloc (ropt_primes[s2param.len_p_rs] * sizeof(long));
  roottype_flag = (char *) malloc (ropt_primes[s2param.len_p_rs]
                                   * sizeof(char));

  if ( subsgl == NULL || submul == NULL || j_idx == NULL ||
       j_idx_i0 == NULL || roottype_flag == NULL ) {
    fprintf(stderr, "Error, cannot allocate memory in %s\n", __func__);
    exit (1);
  }

  bblock_size = L1_cachesize;

  totnbb = (unsigned int) ((s2param.Bmax - s2param.Bmin + 1)
                           / bblock_size);

#if DEBUG_ROOTSIEVE_UV_ONEBLOCK
  fprintf ( stderr,
            "# Stat: totnbb: %u, bblock_size: %ld, total_size: %ld, "
            "sa->len_i: %u, sa->len_j: %u\n",
            totnbb, bblock_size, (long) totnbb * bblock_size,
            sa->len_i, sa->len_j );
#endif

  /* Init index array */
  for ( np = 0; np < s2param.len_p_rs; np ++ ) {
    p = ropt_primes[np];
    subf = (float) p * log ( (float) p) / ((float) p * (float) p - 1.0);
    subsgl[np] = (int16_t) ceil (subf * 1000.0);
    subf = log ( (float) p) / ( (float) p + 1.0);
    submul[np] = (int16_t) ceil (subf * 1000.0);
    roottype_flag[np] = 0;
  }

  /* Idx holders for each r < B */
  for ( r = 0; r < ropt_primes[s2param.len_p_rs]; r ++ ) {
    j_idx[r] = 0;
    j_idx_i0[r] = 0;
  }

  /* For each p < p_bound*/
  for (np = 0; np < s2param.len_p_rs; np ++) {

    p = ropt_primes[np];

    /* e depends on p */
    max_e = (unsigned int) (log (200.0) / log ((double) p));
    pe = 1;
    for (k = 0; k < max_e; k ++)
      pe = pe * p;

    /* pe | MOD in A + MOD*i = u (mod pe), don't need to sieve */
    if (mpz_divisible_ui_p (s2param.MOD, pe) != 0)
      continue;

    /* For each u < p */
    for (u = 0; u < p; u++) {

      i = 0;

      /* compute u->i in A + MOD*i = u (mod p) */
      if (mpz_divisible_ui_p (s2param.MOD, p) != 0) {
        if (mpz_fdiv_ui (s2param.A, p) != u)
          continue;
        else {
          i = -1;
        }
      }
      else {
        /* i >= 0 */
        i = uv2ij_mod (s2param.A, s2param.Amin, s2param.MOD, u, p);
      }

      /* i is kept the same, i_idx denotes the u-dim sieve */
      i_idx = i;

      /* For each i block */
      while (i_idx < (long) sa->len_i) {
        
        /* For each j block on a i-line */
        for (nbb = 0; nbb < totnbb; nbb ++) {

          /* For each r < p_bound */
          for (r = 0; r < p; r++) {

            /* skip */
            if (mpz_divisible_ui_p(poly.gx[r], p) != 0)
              continue;

            /* u*g(r)^2 - f(r)g'(r) + f'(r)g(r) */
            mpz_mul (tmp, poly.gx[r], poly.gx[r]);
            mpz_mul_ui (tmp, tmp, u);
            mpz_sub (tmp, tmp, poly.numerator[r]);

            /* if nbb == 0:
               -- if i_idx == i, compute indices;
               -- elseif i_idx != 0, retrieve;
               if nbb != 0:
               -- next; */
            if (nbb == 0) {
              if (i_idx == i) {

                /* reset for all r < p for the first block */
                roottype_flag[r] = 0;
                j_idx[r] = 0;
                j_idx_i0[r] = 0;

                /* compute v in f(r) + u*r*g(r) + v*g(r) = 0 (mod p) */
                fr_ui = mpz_fdiv_ui (poly.fx[r], p);
                gr_ui = mpz_fdiv_ui (poly.gx[r], p);
                v = compute_v_ui (fr_ui, gr_ui, r, u, p);

                /* compute v->j in B + MOD*j = v (mod p) */
                if (mpz_divisible_ui_p (s2param.MOD, p) != 0) {

                  /* now A + MOD*i = u (mod p)
                     and B + MOD*j = v (mod p) */
                  if (mpz_fdiv_ui (s2param.B, p) == v) {

                    /* case where MOD has p-valuation smaller than e.
                       - If r is multiple, do the lift;
                       - If r is simple, all slots on the array 
                       are equivalent - ignore. */
                    if (mpz_divisible_ui_p(tmp, p) == 0)
                      continue;
                    else
                      roottype_flag[r] = 2;
#if DEBUG_ROOTSIEVE_UV_ONEBLOCK
                    fprintf (stderr, "[mult] f(%u) + ( %u * %u + %u ) "
                             "* g(%u) = 0 (mod %u)\n",
                             r, u, r, v, r, p);
                    fprintf (stderr, " j_idx: %ld\n", i_idx, j_idx[r]);
#endif
                  }
                  else
                    continue;
                }
                else {
                  roottype_flag[r] = 1;

                  /* u -> i in A + MOD*i = u (mod p) has been computed. */
                  /* v -> j in B + MOD*j = v (mod p) */
                  j_idx_i0[r] = uv2ij_mod (s2param.B, s2param.Bmin,
                                           s2param.MOD, v, p);
                  j_idx[r] = j_idx_i0[r];

#if DEBUG_ROOTSIEVE_UV_ONEBLOCK
                  fprintf ( stderr, "[simple] f(%u) + ( %u * %u + %u ) "
                            "* g(%u) = 0 (mod %u)\n",
                            r, u, r, v, r, p );
                  fprintf ( stderr, " i_idx: %ld, j_idx: %ld\n",
                            i_idx, j_idx[r] );
#endif
                }
              }
              /* if nbb == 0, but i_idx != i, retrieve info 
                 from nbb = 0 */
              else {
                /* don't change roottype_flag[np] */
                j_idx[r] = j_idx_i0[r];
              }
            }
            /* nbb != 0, need to find j_idx[r]'s j-position
               with respect to a line */
            else {

              /* prevent overflow when len_i = 1 and j wind back,
                 this happends since the last j-block could too 
                 short and the previous sieve jump out of this block
                 and hence % wind back to the beginning */
              if ((j_idx[r] > (long) sa->len_j) && (nbb == (totnbb-1)))
                  j_idx[r] = sa->len_j;
              else
                j_idx[r] %= sa->len_j;

              /*
              if (r == 1)
                printf ("(u=%u, p=%u, r=%u) nbb: %u, "
                        "idx: %u, j_idx: %u, len_i: %u\n",
                        u, p, r, nbb,
                        i_idx, j_idx[r], sa->len_i);
              */
            }

            /* cases where we don't want to sieve at all */
            if (roottype_flag[r] == 0)
              continue;

            /* r is a simple root for current (u, v, p). Then r
               is simple root for (u, v+i*p, p) for all i. */
            if (mpz_divisible_ui_p(tmp, p) == 0) {
              if (nbb != (totnbb-1)) {
                j_idx[r] = rootsieve_run_line (
                  sa->array,
                  i_idx * sa->len_j + bblock_size * (nbb + 1),
                  i_idx * sa->len_j + j_idx[r],
                  p,
                  subsgl[np] );
              }
              else {
                j_idx[r] = rootsieve_run_line (
                  sa->array,
                  i_idx * sa->len_j + (s2param.Bmax - s2param.Bmin),
                  i_idx * sa->len_j + j_idx[r],
                  p,
                  subsgl[np] );
              }
            }
            /* r is multiple root for current u, p */
            else {
              /* don't sieve in block, assume cm << cs */
              if (nbb == 0 && i_idx == i) {

                /* Two cases:
                   If roottype_flag = 1, then MOD != 0 (mod p),
                   everything is normal;
                   If MOD = 0 (mod p), then at nbb=0, roottype_flag=2;
                   Also must use u (mod pe) instead of u (mod p) */
                rootsieve_run_multroot ( sa, poly, s2param, u, i,
                                         j_idx[r], r, p, max_e,
                                         submul[np] );
              }
            }
          } // next r
        } // next j-block
        if (i_idx == -1)
          break;
        else {
          i_idx += p;
        }
      } // next i-block
    } // next u
  } // next p

  free (subsgl);
  free (submul);
  free (j_idx);
  free (j_idx_i0);
  free (roottype_flag);
  mpz_clear (tmp);
}

#include <algorithm>
#include <atomic>
#include <chrono>
#include <mutex>
#include <vector>
#include "gpu_ropt_sieve.h"

namespace {

struct PolyModCache {
    uint64_t f_hash = 0;
    uint8_t fx_p[ROPT_NPRIMES][200];
    uint8_t gx_p[ROPT_NPRIMES][200];
    uint8_t num_p[ROPT_NPRIMES][200];
    bool valid = false;

    static uint64_t hash_poly(ropt_poly const & poly) {
        uint64_t h = 14695981039346656037ULL;
        for (int s = 0; s < 2; ++s) {
            int deg = poly.cpoly[s]->deg;
            h = (h ^ (uint64_t)deg) * 1099511628211ULL;
            for (int k = 0; k <= deg; ++k) {
                mpz_srcptr c = mpz_poly_coeff_const(poly.cpoly[s], k);
                uint64_t limb = (uint64_t)mpz_get_ui(c) ^ ((uint64_t)mpz_size(c) << 40);
                h = (h ^ limb) * 1099511628211ULL;
            }
        }
        return h;
    }

    void ensure(ropt_poly const & poly, unsigned int len_p_rs) {
        uint64_t const cur_h = hash_poly(poly);
        if (valid && cur_h == f_hash) return;
        f_hash = cur_h;
        for (unsigned int np = 0; np < len_p_rs; ++np) {
            unsigned int const p = ropt_primes[np];
            for (unsigned int r = 0; r < p; ++r) {
                fx_p[np][r] = (uint8_t)mpz_fdiv_ui(poly.fx[r], p);
                gx_p[np][r] = (uint8_t)mpz_fdiv_ui(poly.gx[r], p);
                num_p[np][r] = (uint8_t)mpz_fdiv_ui(poly.numerator[r], p);
            }
        }
        valid = true;
    }
};

static inline void emit_stride_clamped(
    std::vector<GpuSieveStride> & out,
    long j_start,
    long j_end_incl,
    unsigned int step,
    int16_t sub
) {
    if (sub == 0 || step == 0 || j_start < 0 || j_start > j_end_incl) return;
    out.push_back(GpuSieveStride{
        (uint32_t)j_start,
        (uint32_t)j_end_incl,
        (uint32_t)step,
        sub,
        0
    });
}

static void rootsieve_multroot_lift_emit(
    node *currnode,
    std::vector<GpuSieveStride> & out,
    unsigned int *f_ui,
    unsigned int *g_ui,
    unsigned int *fuv_ui,
    int d,
    ropt_s2param const & s2param,
    unsigned int len_B,
    unsigned int p,
    unsigned int max_e,
    unsigned int curr_e,
    int16_t sub
) {
    if (currnode == NULL || curr_e > max_e || sub == 0)
        return;

    int16_t subtmp;
    unsigned int i, j, k, nroots, pe, pl, pem1, fr, gr, step;
    node *tmpnode = NULL, *tmpnode2 = NULL;
    long i_idx, j_idx;

    pe = pem1 = 1;
    for (k = 0; k < curr_e - 1; k++)
        pem1 = pem1 * p;
    pe = pem1 * p;

    pl = p;
    while (mpz_divisible_ui_p(s2param.MOD, pl) != 0) {
        pl *= p;
    }
    pl /= p;

    while (currnode != NULL) {
        for (nroots = 0; nroots < currnode->nr; nroots++) {
            gr = eval_poly_ui_mod(g_ui, 1, currnode->r[nroots], pe);
            if (gr % p == 0)
                continue;
            compute_fuv_ui(fuv_ui, f_ui, g_ui, d, currnode->u, currnode->v, pe);
            fr = eval_poly_ui_mod(fuv_ui, d, currnode->r[nroots], pe);
            fr = fr / pem1;
            fr = (unsigned int)solve_lineq(fr, gr, 0, p);

            if (currnode->r[nroots] % p == 0) {
                for (i = 0; i < p; i++) {
                    if (mpz_divisible_ui_p(s2param.MOD, p) != 0 &&
                        mpz_divisible_ui_p(s2param.MOD, pe) != 0) {
                        if (mpz_fdiv_ui(s2param.B, pe) != (currnode->v + fr * pem1) ||
                            mpz_fdiv_ui(s2param.A, pe) != (currnode->u + i * pem1))
                            continue;
                    }
                    for (k = 0; k < p; k++)
                        insert_node(currnode, &tmpnode, currnode->u + i * pem1,
                                    currnode->v + fr * pem1,
                                    currnode->r[nroots] + k * pem1, curr_e, p, pe, 0);
                    for (k = 0; k < p; k++)
                        insert_node(currnode, &tmpnode, currnode->u + pem1 * i,
                                    currnode->v + pem1 * fr,
                                    currnode->r[nroots] + k * pem1, curr_e, p, pe, 2);
                }
            } else {
                for (j = 0; j < p; j++) {
                    i = solve_lineq(j, currnode->r[nroots], fr, p);
                    if (mpz_divisible_ui_p(s2param.MOD, p) != 0 &&
                        mpz_divisible_ui_p(s2param.MOD, pe) != 0) {
                        if (mpz_fdiv_ui(s2param.B, pe) != (currnode->v + j * pem1) ||
                            mpz_fdiv_ui(s2param.A, pe) != (currnode->u + i * pem1))
                            continue;
                    }
                    for (k = 0; k < p; k++)
                        insert_node(currnode, &tmpnode, currnode->u + pem1 * i,
                                    currnode->v + pem1 * j,
                                    currnode->r[nroots] + k * pem1, curr_e, p, pe, 2);
                }
            }
        }

        rootsieve_multroot_lift_emit(
            currnode->firstchild, out, f_ui, g_ui, fuv_ui, d,
            s2param, len_B, p, max_e, curr_e + 1, sub);

        if (curr_e == max_e) {
            tmpnode = currnode->firstchild;
            while (tmpnode != NULL) {
                if (mpz_divisible_ui_p(s2param.MOD, p) != 0) {
                    if (mpz_divisible_ui_p(s2param.MOD, pe) != 0) {
                        tmpnode2 = tmpnode;
                        tmpnode = tmpnode->nextsibling;
                        free_node(&tmpnode2);
                        continue;
                    } else {
                        j_idx = rootsieve_run_multroot_lift_idx(
                            tmpnode->v, s2param.Bmin, s2param.B, s2param.MOD, pl, pe);
                        i_idx = rootsieve_run_multroot_lift_idx(
                            tmpnode->u, s2param.Amin, s2param.A, s2param.MOD, pl, pe);
                        step = pe / pl;
                    }
                } else {
                    j_idx = uv2ij_mod(s2param.B, s2param.Bmin, s2param.MOD, tmpnode->v, pe);
                    i_idx = uv2ij_mod(s2param.A, s2param.Amin, s2param.MOD, tmpnode->u, pe);
                    step = pe;
                }
                subtmp = (int16_t)ceil((double)sub / (double)pem1 * tmpnode->nr);
                if (i_idx == 0) {
                    emit_stride_clamped(out, j_idx, (long)len_B - 1, step, subtmp);
                }
                tmpnode2 = tmpnode;
                tmpnode = tmpnode->nextsibling;
                free_node(&tmpnode2);
            }
        }

        tmpnode = currnode;
        currnode = currnode->nextsibling;
        if (currnode != NULL)
            (currnode->parent)->firstchild = currnode;

        if (mpz_divisible_ui_p(s2param.MOD, p) != 0) {
            if (mpz_divisible_ui_p(s2param.MOD, pem1) != 0) {
                free_node(&tmpnode);
                continue;
            } else {
                j_idx = rootsieve_run_multroot_lift_idx(
                    tmpnode->v, s2param.Bmin, s2param.B, s2param.MOD, pl, pem1);
                i_idx = rootsieve_run_multroot_lift_idx(
                    tmpnode->u, s2param.Amin, s2param.A, s2param.MOD, pl, pem1);
                step = pem1 / pl;
            }
        } else {
            j_idx = uv2ij_mod(s2param.B, s2param.Bmin, s2param.MOD, tmpnode->v, pem1);
            i_idx = uv2ij_mod(s2param.A, s2param.Amin, s2param.MOD, tmpnode->u, pem1);
            step = pem1;
        }
        subtmp = (int16_t)ceil((double)sub / (double)pem1 * (double)p * tmpnode->nr);
        if (i_idx == 0) {
            emit_stride_clamped(out, j_idx, (long)len_B - 1, step, subtmp);
        }
        free_node(&tmpnode);
    }
}

static void rootsieve_multroot_emit(
    std::vector<GpuSieveStride> & out,
    ropt_poly const & rs,
    ropt_s2param const & s2param,
    unsigned int len_B,
    unsigned int u,
    long i_start,
    long j_start,
    unsigned int r,
    unsigned int p,
    unsigned int e,
    int16_t sub
) {
    if (e <= 1) {
        if (i_start == 0) {
            emit_stride_clamped(out, j_start, (long)len_B - 1, p, sub);
        }
        return;
    }
    unsigned int pe = 1;
    for (unsigned int k = 0; k < e; k++) pe *= p;
    int d = mpz_poly_degree(rs.cpoly[1]);
    std::vector<unsigned int> f_ui(d + 1), fuv_ui(d + 1), g_ui(2);
    reduce_poly_uint(f_ui.data(), rs.cpoly[1], pe);
    reduce_poly_uint(g_ui.data(), rs.cpoly[0], pe);

    cxx_mpz tmpz;
    ij2uv(s2param.B, s2param.MOD, s2param.Bmin, j_start, tmpz);
    unsigned int v = (unsigned int)mpz_fdiv_ui(tmpz, p);

    node *root = new_node();
    node *tmpnode = NULL;
    insert_node(root, &tmpnode, u, v, r, 1, p, p, 2);
    rootsieve_multroot_lift_emit(
        root->firstchild, out, f_ui.data(), g_ui.data(), fuv_ui.data(),
        d, s2param, len_B, p, e, 2, sub);
    free_node(&root);
}

static void build_1d_strides(
    ropt_poly const & poly,
    ropt_s2param const & s2param,
    unsigned int len_B,
    std::vector<GpuSieveStride> & strides
) {
    strides.clear();
    static thread_local PolyModCache cache;
    cache.ensure(poly, s2param.len_p_rs);

    for (unsigned int np = 0; np < s2param.len_p_rs; ++np) {
        unsigned int const p = ropt_primes[np];
        float subf = (float)p * log((float)p) / ((float)p * (float)p - 1.0);
        int16_t const subsgl = (int16_t)ceil(subf * 1000.0);
        subf = log((float)p) / ((float)p + 1.0);
        int16_t const submul = (int16_t)ceil(subf * 1000.0);
        unsigned int const max_e = (unsigned int)(log(200.0) / log((double)p));
        unsigned int pe_top = 1;
        for (unsigned int ek = 0; ek < max_e; ++ek) pe_top *= p;
        if (mpz_divisible_ui_p(s2param.MOD, pe_top) != 0) continue;

        unsigned int const mod_p = (unsigned int)mpz_fdiv_ui(s2param.MOD, p);
        unsigned int const A_p = (unsigned int)mpz_fdiv_ui(s2param.A, p);
        unsigned int const B_p = (unsigned int)mpz_fdiv_ui(s2param.B, p);

        long const amin_mod = ((s2param.Amin % (long)p) + (long)p) % (long)p;
        long const bmin_mod = ((s2param.Bmin % (long)p) + (long)p) % (long)p;

        if (mod_p == 0) {
            if (max_e <= 1) continue;
            unsigned int const u = A_p;
            for (unsigned int r = 0; r < p; ++r) {
                unsigned int const gx = cache.gx_p[np][r];
                if (gx == 0) continue;
                unsigned int const fx = cache.fx_p[np][r];
                unsigned int const v = compute_v_ui(fx, gx, r, u, p);
                if (v != B_p) continue;
                unsigned int const num = cache.num_p[np][r];
                unsigned int const lhs = (u * gx * gx) % p;
                if (lhs == num) {
                    rootsieve_multroot_emit(
                        strides, poly, s2param, len_B, u, -1, 0, r, p, max_e, submul);
                }
            }
            continue;
        }

        unsigned int const u = (A_p + mod_p * (unsigned int)amin_mod) % p;
        unsigned int const inv_mod = (unsigned int)solve_lineq(0, mod_p, 1, p);
        unsigned int const B_at_0 = (B_p + mod_p * (unsigned int)bmin_mod) % p;

        for (unsigned int r = 0; r < p; ++r) {
            unsigned int const gx = cache.gx_p[np][r];
            if (gx == 0) continue;
            unsigned int const fx = cache.fx_p[np][r];
            unsigned int const num = cache.num_p[np][r];
            unsigned int const v = compute_v_ui(fx, gx, r, u, p);

            unsigned int const diff = (v + p - B_at_0) % p;
            long const j0 = (long)((diff * inv_mod) % p);

            unsigned int const lhs = (u * gx * gx) % p;
            if (lhs != num) {
                emit_stride_clamped(strides, j0, (long)len_B - 1, p, subsgl);
            } else {
                rootsieve_multroot_emit(
                    strides, poly, s2param, len_B, u, 0, j0, r, p, max_e, submul);
            }
        }
    }
}

static bool env_on(char const * name) {
    char const * v = getenv(name);
    return v && v[0] != '\0' && v[0] != '0';
}

struct VerifyStats {
    std::atomic<uint64_t> checked{0}, score_mismatch{0}, exact_j_mismatch{0};
    std::atomic<uint64_t> murphy_checked{0}, murphy_mismatch{0};
    std::mutex err_mtx;
    double max_murphy_rel_err = 0.0;
    std::once_flag once;
};
static VerifyStats g_vstats;
static void print_verify_stats() {
    fprintf(stderr, "VERIFY_SIEVE checked=%llu score_mismatch=%llu j_mismatch=%llu\n",
            (unsigned long long)g_vstats.checked.load(),
            (unsigned long long)g_vstats.score_mismatch.load(),
            (unsigned long long)g_vstats.exact_j_mismatch.load());
    fprintf(stderr, "VERIFY_MURPHY checked=%llu mismatch=%llu max_rel_err=%.3e\n",
            (unsigned long long)g_vstats.murphy_checked.load(),
            (unsigned long long)g_vstats.murphy_mismatch.load(),
            g_vstats.max_murphy_rel_err);
}

static void cpu_shift_divp(mpz_poly_ptr H, unsigned long r, unsigned long p) {
    mpz_t t;
    mpz_init(t);
    for (int i = 1; i <= H->deg; i++) {
        for (int k = H->deg - i; k < H->deg; k++) {
            mpz_divexact_ui(t, mpz_poly_coeff_const(H, k + 1), p);
            mpz_addmul_ui(mpz_poly_coeff(H, k), t, r);
        }
    }
    mpz_clear(t);
}

static double cpu_special_val0(mpz_poly_srcptr f, unsigned long p, gmp_randstate_ptr rstate) {
    double v;
    mpz_t c;
    int d = f->deg;
    mpz_poly g, H;

    mpz_init(c);
    mpz_poly_content(c, f);
    for (v = 0.0; mpz_divisible_ui_p(c, p); v++, mpz_divexact_ui(c, c, p))
        ;

    mpz_poly_init(g, d);
    g->deg = d;
    if (v != 0.0) {
        mpz_ui_pow_ui(c, p, (unsigned long)v);
        for (int i = 0; i <= d; i++)
            mpz_divexact(mpz_poly_coeff(g, i), mpz_poly_coeff_const(f, i), c);
    } else {
        mpz_poly_set(g, f);
    }

    mpz_poly_init(H, d);
    H->deg = d;
    mpz_set_ui(c, 1);
    for (int i = 0; i <= d; i++) {
        mpz_mul(mpz_poly_coeff(H, i), mpz_poly_coeff_const(g, i), c);
        mpz_mul_ui(c, c, p);
    }

    unsigned long *roots = (unsigned long *)malloc((size_t)d * sizeof(unsigned long));
    unsigned int nroots = mpz_poly_roots_ulong(roots, g, p, rstate);
    unsigned long r0 = 0;
    for (unsigned int i = 0; i < nroots; i++) {
        unsigned long r = roots[i];
        mpz_poly_eval_diff_ui(c, g, r);
        if (mpz_divisible_ui_p(c, p) == 0) {
            v += 1.0 / (double)(p - 1);
        } else {
            cpu_shift_divp(H, r - r0, p);
            r0 = r;
            v += cpu_special_val0(H, p, rstate) / (double)p;
        }
    }
    free(roots);
    mpz_poly_clear(H);
    mpz_poly_clear(g);
    mpz_clear(c);
    return v;
}

static double cpu_special_valuation_ramified(
    mpz_poly_srcptr f, unsigned long p, mpz_srcptr disc, gmp_randstate_ptr rstate
) {
    double pd = (double)p;
    int d = f->deg;
    int pvaluation_disc = 0;
    if (mpz_divisible_ui_p(disc, p)) {
        mpz_t t;
        pvaluation_disc++;
        mpz_init(t);
        mpz_divexact_ui(t, disc, p);
        if (mpz_divisible_ui_p(t, p))
            pvaluation_disc++;
        mpz_clear(t);
    }
    int p_divides_lc = mpz_divisible_ui_p(mpz_poly_lc(f), p);
    if (pvaluation_disc == 0) {
        unsigned int e = mpz_poly_roots_ulong(NULL, f, p, rstate);
        if (p_divides_lc) e++;
        return (pd * e) / (pd * pd - 1.0);
    } else if (pvaluation_disc == 1) {
        unsigned int e = mpz_poly_roots_ulong(NULL, f, p, rstate);
        if (p_divides_lc) e++;
        return (pd * e - 1.0) / (pd * pd - 1.0);
    } else {
        double v = cpu_special_val0(f, p, rstate) * pd;
        if (p_divides_lc) {
            mpz_poly G;
            mpz_t t;
            mpz_poly_init(G, d);
            mpz_init_set_ui(t, 1);
            for (int i = 0; i <= d; i++) {
                mpz_mul(mpz_poly_coeff(G, i), mpz_poly_coeff_const(f, d - i), t);
                mpz_mul_ui(t, t, p);
            }
            mpz_poly_cleandeg(G, d);
            v += cpu_special_val0(G, p, rstate);
            mpz_poly_clear(G);
            mpz_clear(t);
        }
        return v / (pd + 1.0);
    }
}

static void pack_murphy_cand(mpz_poly_srcptr f, mpz_poly_srcptr g, GpuMurphyCand & out) {
    memset(&out, 0, sizeof(out));
    int deg = f->deg;
    out.deg = deg;
    if (deg < 2 || deg > GPU_ROPT_MAX_DEG || g->deg != 1) {
        out.too_wide = 1;
        return;
    }
    for (int k = 0; k <= deg; ++k) {
        mpz_srcptr c = mpz_poly_coeff_const(f, k);
        if (mpz_sizeinbase(c, 2) > 256) {
            out.too_wide = 1;
            return;
        }
        out.f_neg[k] = (mpz_sgn(c) < 0) ? 1 : 0;
        size_t cnt = 0;
        mpz_export(out.f_limbs[k], &cnt, -1, sizeof(uint64_t), 0, 0, c);
        out.f_d[k] = mpz_get_d(c);
    }
    out.g_d[0] = mpz_get_d(mpz_poly_coeff_const(g, 0));
    out.g_d[1] = mpz_get_d(mpz_poly_coeff_const(g, 1));
    out.skew = L2_combined_skewness2(g, f);
}

struct MurphyBatchBuf {
    std::vector<cxx_mpz> u, v;
    std::vector<cxx_mpz_poly> f, g;
    std::vector<GpuMurphyCand> cands;
    std::vector<GpuMurphyOut> outs;
    std::vector<double> alpha_f, murphy_E;
    std::vector<int> gpu_idx;
    mpz_t disc;
    gmp_randstate_t rstate;
    int cap = 0;

    MurphyBatchBuf() {
        mpz_init(disc);
        gmp_randinit_default(rstate);
    }
    ~MurphyBatchBuf() {
        mpz_clear(disc);
        gmp_randclear(rstate);
    }
    void ensure(int n, int /*max_deg*/) {
        if (n <= cap) return;
        cap = n;
        u.resize(cap);
        v.resize(cap);
        f.resize(cap);
        g.resize(cap);
        cands.resize(cap);
        outs.resize(cap);
        alpha_f.resize(cap);
        murphy_E.resize(cap);
    }
};

} // namespace



/**
 * Rootsieve for f + (u*x +v)*g for each sublattice
 */
static inline void
rootsieve_one_sublattice ( ropt_poly const & poly,
                           ropt_s2param & s2param,
                           ropt_param_srcptr param,
                           ropt_info_ptr info,
                           MurphyE_pq *global_E_pqueue)
{
  int i;
  unsigned long j, len_A, len_B, size_array_mem, size_B_block;
  long tmpBmax, tmpBmin;
  double MurphyE, best_MurphyE;
  mpz_t tmpv, tmpu;
  MurphyE_pq *local_E_pqueue;
  sievescore_pq *sievescore;
  sievearray_t sa; /* the rootsieve scores are recorded in sa->array[],
                      which is an array of int16_t,
                      cf https://gitlab.inria.fr/cado-nfs/cado-nfs/-/issues/21542 */

  /* sieving length */
  len_A = (unsigned long) (s2param.Amax - s2param.Amin + 1);
  len_B = (unsigned long) (s2param.Bmax - s2param.Bmin + 1);

  /* size of sieving array that fits in memory, may change later */
  size_array_mem = SIZE_SIEVEARRAY;
  if (len_B < (double) size_array_mem / len_A)
    size_array_mem = len_B * len_A;
  if (size_array_mem <= (unsigned long) len_A) {
    fprintf (stderr, "Error: Amax - Amin + 1 = %lu is too long. "
             "This happend when A is too large while B is "
             "too small. Ropt doesn't support this yet.\n",
             s2param.Amax - s2param.Amin + 1);
    exit(1);
  }

  /* size of B block that fits in memory at one time. Note:
     the siever is inefficient when len_A is large since
     the 2d-sieve is in the short L1-cache blocks. */
  size_B_block = (unsigned long) ((double)size_array_mem/(double)len_A);

  /* repair */
  size_array_mem = len_A * size_B_block;

  /* init structs: if tune mode, look for less top candidates; */
  if (info->mode == ROPT_MODE_TUNE) {
    new_sievescore_pq (&sievescore, TUNE_NUM_TOPALPHA_SIEVEARRAY);
    new_MurphyE_pq (&local_E_pqueue, TUNE_NUM_TOPE_SUBLATTICE);
  }
  else {
    new_sievescore_pq (&sievescore, NUM_TOPALPHA_SIEVEARRAY);
    new_MurphyE_pq (&local_E_pqueue, NUM_TOPE_SUBLATTICE);
  }
  if (len_A == 1 && !env_on("GPU_ROPT_CPU_SIEVE") && !env_on("GPU_ROPT_VERIFY")) {
    sa->len_i = 0; sa->len_j = 0; sa->array = nullptr;
  } else {
    sievearray_init (sa, len_A, size_B_block);
  }
  mpz_init (tmpv);
  mpz_init (tmpu);
  tmpBmax = s2param.Bmax;
  tmpBmin = s2param.Bmin;

  /* for each i -> each u = A + MOD * i */
  unsigned long st = milliseconds ();
  do {

    /* fo reach block of size size_B_block */
    s2param.Bmax = s2param.Bmin + size_B_block - 1;
    if (s2param.Bmax > tmpBmax)
      s2param.Bmax = tmpBmax;

#if 0
    fprintf (stderr, "[%ld, %ld] ", s2param.Bmin, s2param.Bmax);
#endif


#ifdef TIMING_ROPT_STAGE2
    unsigned long st = milliseconds_thread ();
#endif    
    /* root sieve for v. Note, s2param with updated Bmin 
       and Bmax will be used in rootsieve_v(). */
    bool const use_gpu_sieve = (len_A == 1) && !env_on("GPU_ROPT_CPU_SIEVE");
    bool const do_verify = env_on("GPU_ROPT_VERIFY");
    if (do_verify) std::call_once(g_vstats.once, []() { std::atexit(print_verify_stats); });

    if (use_gpu_sieve) {
      unsigned int const cur_len_B = (unsigned int)(s2param.Bmax - s2param.Bmin + 1);
      int const top_k = sievescore->len - 1;
      int16_t const init_val = (int16_t)ceil((float)SUP_ALPHA * 1000.0);
      static thread_local std::vector<GpuSieveStride> strides;
      static thread_local std::vector<GpuTopSlot> gpu_top;
      if ((int)gpu_top.size() < top_k) gpu_top.resize(top_k);
      build_1d_strides(poly, s2param, cur_len_B, strides);
      int const n_got = gpu_rootsieve_1d_run(
          strides.data(), (int)strides.size(), cur_len_B, init_val, top_k, gpu_top.data());
      for (int k = 0; k < n_got; ++k) {
        insert_sievescore_pq(sievescore, 0, (long)gpu_top[k].j, (int16_t)gpu_top[k].score);
      }

      if (do_verify && g_vstats.checked.load() < 64) {
        sievearray_reset(sa);
        rootsieve_one_block(sa, poly, s2param);
        sievescore_pq *cpu_pq = nullptr;
        new_sievescore_pq(&cpu_pq, sievescore->len);
        for (j = 0; j < cur_len_B; j++)
          insert_sievescore_pq(cpu_pq, 0, (long)j, sa->array[j]);
        std::vector<std::pair<int16_t, long>> c_vec, g_vec;
        for (int idx = 1; idx < cpu_pq->used; ++idx)
          c_vec.push_back({cpu_pq->alpha[idx], cpu_pq->j[idx]});
        for (int k = 0; k < n_got; ++k)
          g_vec.push_back({(int16_t)gpu_top[k].score, (long)gpu_top[k].j});
        std::sort(c_vec.begin(), c_vec.end());
        std::sort(g_vec.begin(), g_vec.end());
        g_vstats.checked++;
        if (c_vec.size() != g_vec.size()) {
          g_vstats.score_mismatch++;
        } else {
          for (size_t k = 0; k < c_vec.size(); ++k) {
            if (c_vec[k].first != g_vec[k].first) {
              g_vstats.score_mismatch++;
              fprintf(stderr, "MISMATCH k=%zu CPU=(%d, j=%ld) GPU=(%d, j=%ld) lenB=%u\n",
                      k, c_vec[k].first, c_vec[k].second, g_vec[k].first, g_vec[k].second, cur_len_B);
              break;
            }
            if (c_vec[k].second != g_vec[k].second) {
              g_vstats.exact_j_mismatch++;
            }
          }
        }
        free_sievescore_pq(&cpu_pq);
      }
    } else {
      rootsieve_one_block (sa, poly, s2param);
      for (j = 0; j < size_array_mem; j++) {
        insert_sievescore_pq ( sievescore,
                               (j - j % (size_B_block)) / size_B_block,
                               j % (size_B_block),
                               sa->array[j] );
      }
    }

#ifdef TIMING_ROPT_STAGE2
    st = milliseconds_thread () - st;
    printf ( "insert %lu", st);
    st = milliseconds_thread ();
    /* the following print_poly_fg ~ sieve_array 2^18  */
#endif    

    /* put sievescore into the MurphyE priority queue */
    {
      int const n_cand = sievescore->used - 1;
      bool const use_gpu_murphy = (n_cand > 0) &&
                                  !env_on("GPU_ROPT_CPU_MURPHY") &&
                                  (get_alpha_bound() == 2000) &&
                                  (MURPHY_K == GPU_ROPT_MURPHY_K);
      bool const do_verify_m = env_on("GPU_ROPT_VERIFY");
      if (do_verify_m) std::call_once(g_vstats.once, []() { std::atexit(print_verify_stats); });

      if (!use_gpu_murphy) {
        for (i = 1; i < sievescore->used; i++) {
          ij2uv (s2param.A, s2param.MOD, s2param.Amin, sievescore->i[i], tmpu);
          ij2uv (s2param.B, s2param.MOD, s2param.Bmin, sievescore->j[i], tmpv);
          compute_fuv_mp (s2param.f, poly.cpoly[1], poly.cpoly[0], tmpu, tmpv);
          mpz_poly_set (s2param.g, poly.cpoly[0]);
          sopt_local_descent (s2param.f, s2param.g, s2param.f, s2param.g, 1, -1, SOPT_DEFAULT_MAX_STEPS, 0);
          MurphyE = print_poly_fg (s2param.f, s2param.g, poly.cpoly.n, 0);
          insert_MurphyE_pq (local_E_pqueue, info->w, tmpu, tmpv, s2param.MOD, MurphyE);
        }
      } else {
        static thread_local MurphyBatchBuf mbuf;
        mbuf.ensure(n_cand, poly.cpoly[1]->deg);
        mbuf.gpu_idx.clear();

        for (int k = 0; k < n_cand; ++k) {
          int const idx = k + 1;
          ij2uv (s2param.A, s2param.MOD, s2param.Amin, sievescore->i[idx], mbuf.u[k]);
          ij2uv (s2param.B, s2param.MOD, s2param.Bmin, sievescore->j[idx], mbuf.v[k]);
          compute_fuv_mp (mbuf.f[k], poly.cpoly[1], poly.cpoly[0], mbuf.u[k], mbuf.v[k]);
          mpz_poly_set (mbuf.g[k], poly.cpoly[0]);
          sopt_local_descent (mbuf.f[k], mbuf.g[k], mbuf.f[k], mbuf.g[k], 1, -1, SOPT_DEFAULT_MAX_STEPS, 0);
          pack_murphy_cand(mbuf.f[k], mbuf.g[k], mbuf.cands[k]);
        }

        gpu_ropt_alpha_batch(mbuf.cands.data(), n_cand, mbuf.outs.data());

        int p_count = 0;
        const uint32_t *primes = gpu_ropt_primes_le_2000(&p_count);
        for (int k = 0; k < n_cand; ++k) {
          if (mbuf.cands[k].too_wide) {
            mbuf.murphy_E[k] = print_poly_fg(mbuf.f[k], mbuf.g[k], poly.cpoly.n, 0);
            continue;
          }
          uint32_t any_ram = 0;
          for (int w = 0; w < GPU_ROPT_RAM_WORDS; ++w)
            any_ram |= mbuf.outs[k].ram_mask[w];

          double alpha_f = mbuf.outs[k].alpha_unram;
          if (any_ram) {
            mpz_poly_discriminant(mbuf.disc, mbuf.f[k]);
            for (int w = 0; w < GPU_ROPT_RAM_WORDS; ++w) {
              uint32_t mask = mbuf.outs[k].ram_mask[w];
              while (mask) {
                int bit = __builtin_ctz(mask);
                int pidx = (w << 5) + bit;
                if (pidx < p_count) {
                  unsigned long p = primes[pidx];
                  double ev = cpu_special_valuation_ramified(mbuf.f[k], p, mbuf.disc, mbuf.rstate);
                  double term = (1.0 / (double)(p - 1) - ev) * log((double)p);
                  alpha_f += term;
                }
                mask &= (mask - 1u);
              }
            }
          }
          mbuf.alpha_f[k] = alpha_f;
          mbuf.gpu_idx.push_back(k);
        }

        if (!mbuf.gpu_idx.empty()) {
          /* Pack compactly if any fallback occurred; in practice gpu_idx.size() == n_cand */
          int const ng = (int)mbuf.gpu_idx.size();
          if (ng == n_cand) {
            gpu_ropt_murphy_batch(mbuf.cands.data(), mbuf.alpha_f.data(), ng,
                                  0.569959993064325, bound_f, bound_g, area, mbuf.murphy_E.data());
          } else {
            std::vector<GpuMurphyCand> gc(ng);
            std::vector<double> ga(ng), ge(ng);
            for (int t = 0; t < ng; ++t) {
              gc[t] = mbuf.cands[mbuf.gpu_idx[t]];
              ga[t] = mbuf.alpha_f[mbuf.gpu_idx[t]];
            }
            gpu_ropt_murphy_batch(gc.data(), ga.data(), ng,
                                  0.569959993064325, bound_f, bound_g, area, ge.data());
            for (int t = 0; t < ng; ++t)
              mbuf.murphy_E[mbuf.gpu_idx[t]] = ge[t];
          }
        }

        for (int k = 0; k < n_cand; ++k) {
          MurphyE = mbuf.murphy_E[k];
          if (do_verify_m) {
            double cpu_E = print_poly_fg(mbuf.f[k], mbuf.g[k], poly.cpoly.n, 0);
            double denom = std::max(std::abs(cpu_E), 1e-30);
            double rel = std::abs(MurphyE - cpu_E) / denom;
            g_vstats.murphy_checked++;
            if (rel > 1e-6) {
              g_vstats.murphy_mismatch++;
              fprintf(stderr, "MURPHY MISMATCH k=%d CPU=%.12e GPU=%.12e rel=%.3e\n",
                      k, cpu_E, MurphyE, rel);
            }
            std::lock_guard<std::mutex> lk(g_vstats.err_mtx);
            if (rel > g_vstats.max_murphy_rel_err) g_vstats.max_murphy_rel_err = rel;
          }
          insert_MurphyE_pq (local_E_pqueue, info->w, mbuf.u[k], mbuf.v[k], s2param.MOD, MurphyE);
        }
      }
    }

    /* next j */
    s2param.Bmin = s2param.Bmax + 1;

    /* reset sieve array and priority queue */
    if (sa->array) sievearray_reset (sa);
    reset_sievescore_pq (sievescore);

  } while (s2param.Bmin < tmpBmax);

  /* recover */
  s2param.Bmax = tmpBmax;
  s2param.Bmin = tmpBmin;

  /* output polynomials */
  MurphyE = 0.0;
  best_MurphyE = 0.0;
  for (i = 1; i < local_E_pqueue->used; i ++) {
    
    if (param->verbose >= 3 && info->mode == ROPT_MODE_INIT) {
      gmp_fprintf ( stderr, "# Found (%3dth) E: %1.2e (w=%d, u=%Zd, v=%Zd)\n",
                    i, 
                    local_E_pqueue->E[i],
                    local_E_pqueue->w[i],
                    local_E_pqueue->u[i],
                    local_E_pqueue->v[i]
                    );

      if (param->verbose >= 4) {

        compute_fuv_mp (s2param.f, poly.cpoly[1], poly.cpoly[0],
                        local_E_pqueue->u[i], local_E_pqueue->v[i]);

        print_poly_fg (s2param.f, s2param.g, poly.cpoly.n, 1);

        fprintf (stderr, "\n");
      }
    }

    /* insert E scores to a global queue (before optimization) */
    insert_MurphyE_pq ( global_E_pqueue,
                        local_E_pqueue->w[i],
                        local_E_pqueue->u[i],
                        local_E_pqueue->v[i],
                        local_E_pqueue->modulus[i],
                        local_E_pqueue->E[i] );

    MurphyE += local_E_pqueue->E[i];
    if (best_MurphyE < local_E_pqueue->E[i])
      best_MurphyE = local_E_pqueue->E[i];
  }

  /* compute average E*/
  info->ave_MurphyE = MurphyE / (double) (local_E_pqueue->used - 1);
  info->best_MurphyE = best_MurphyE;
  
  /* output stats */
  if (param->verbose >= 2 && info->mode == ROPT_MODE_INIT) {
    gmp_fprintf ( stderr,
                  "# Stat: ave. E of top %ld polynomials: "
                  "%1.2e (%Zd, %Zd)\n",
                  local_E_pqueue->used - 1,
                  info->ave_MurphyE,
                  (mpz_srcptr) s2param.A,
                  (mpz_srcptr) s2param.B );
    if (param->verbose >= 3) {
      fprintf ( stderr, "# Stat: root sieve took %lums\n",
                milliseconds () - st );
    }
  }

  /* free */
  if (sa->array) sievearray_free (sa);
  free_sievescore_pq (&sievescore);
  free_MurphyE_pq (&local_E_pqueue);
  mpz_clear (tmpv);
  mpz_clear (tmpu);
}


/**
 * Stage 2: root sieve on the sublattice points;
 * Call rootsieve_uv().
 */
void
ropt_stage2 ( ropt_poly const & poly,
              ropt_s2param & s2param,
              ropt_param_srcptr param,
              ropt_info_ptr info,
              MurphyE_pq *global_E_pqueue,
              int w) // enforce w explicitly.
{
  if (param->verbose >= 3 && info->mode == ROPT_MODE_INIT)
    ropt_s2param_print (s2param);

  info->w = w;
  compute_fuv_mp (s2param.f, poly.cpoly[1], poly.cpoly[0],
                  s2param.A, s2param.B);

  /* sieve fuv */
  rootsieve_one_sublattice (poly, s2param, param, info, global_E_pqueue);
}
