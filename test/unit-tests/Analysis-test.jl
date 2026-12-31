using Test
using Paulimorphic

@testset "Analysis.jl" begin

@testset "getFrustrationInfo" begin
    #> Edges must be strictly-upper-triangular, in range, and unique
    wellFormed(nodes, edges) =
    all(e -> 1 <= e[1] < e[2] <= length(nodes), edges) && allunique(collect(edges))

    #> Single-site canonical (isless) order is  I < Z < X < Y.
    X, Y, Z, Id = PauliStr([symX]), PauliStr([symY]), PauliStr([symZ]), PauliStr([symI])

    @testset "vector overload — no merge, input order preserved" begin
        #> {X, Y, Z} pairwise anticommute -> complete triangle, nodes in input order
        nodes, edges = getFrustrationInfo([X, Y, Z])
        @test nodes == [X, Y, Z]
        @test edges == [(1, 2), (1, 3), (2, 3)]

        #> Duplicates are NOT merged on the vector path; all commute -> no edges
        nodes, edges = getFrustrationInfo([X, X, Id])
        @test nodes == [X, X, Id]
        @test isempty(edges)

        #> Singleton -> no edges
        _, edges = getFrustrationInfo([X])
        @test isempty(edges)
    end

    @testset "PauliSum merge semantics into the graph" begin
        #> Two X's each below threshold individually, but their coeffs SUM above it,
        #> so after merging a single X node survives (would vanish if merge were skipped)
        h = PauliSum([X, X, Z], [0.06, 0.06, 1.0])
        nodes, edges = getFrustrationInfo(curtail(h, 0.1))
        @test nodes == [Z, X]   #>> canonical order Z < X
        @test edges == [(1, 2)] #>> Z, X anticommute

        #> Exact cancellation: X + (−X) merges to zero and is dropped, leaving only Z
        nodes, edges = PauliSum([X, X, Z], [1.0, -1.0, 1.0]) |> getFrustrationInfo
        @test nodes == [Z]
        @test isempty(edges)
    end

    @testset "Filtering an anticommuting pair" begin
        a = PauliSum([X], 1.0 + im)
        b = PauliSum([Z], 1.0 - im)
        h = a + b
        for t in (prevfloat(2.0), 2.0)
            edges = last(getFrustrationInfo(h, t))
            @test isempty(edges) == checkCommute(a, b; normTolerance=t)
            @test checkAntiCom(a, b; normTolerance=t)
        end
        @test last(getFrustrationInfo(h, 2.0; inclusive=true)) == [(1, 2)]

        #> Rounding the magnitude to one would discard a strictly heavier edge
        u, v = X => complex(1.0, 2.0^-60), Z => 1.0
        h = PauliSum([X, Z], [u.second, v.second])
        for t in (1.0, nextfloat(1.0))
            edges = last(getFrustrationInfo(h, t))
            @test isempty(edges) == checkCommute(u, v; normTolerance=t) == (t > 1)
        end
    end

    @testset "node filtering & index alignment — front drop" begin
        #> [Id, Z, X] with I (coeff 0.01) filtered -> [Z, X].
        h = PauliSum([Id, Z, X], [0.01, 1.0, 1.0])
        nodes, edges = getFrustrationInfo(curtail(h, 0.1))
        @test nodes == [Z, X]
        @test edges == [(1, 2)]
    end

    @testset "node filtering & index alignment — middle drop" begin
        ZI, IZ = PauliStr([symZ, symI]), PauliStr([symI, symZ])
        XX, YY = PauliStr([symX, symX]), PauliStr([symY, symY])
        #> [ZI, IZ, XX, YY] with IZ (coeff 0.01) filtered -> [ZI, XX, YY].
        h = PauliSum([ZI, IZ, XX, YY], [1.0, 0.01, 1.0, 1.0])
        nodes, edges = getFrustrationInfo(curtail(h, 0.1))
        @test nodes == [ZI, XX, YY]
        @test edges == [(1, 2), (1, 3)]
        #> the buggy version returns {(1,3),(2,3)} here — pin the exact correct set
        @test (2, 3) ∉ edges && (1, 2) ∈ edges
    end

    @testset "edge thresholds are strict (>) by default" begin
        @test_throws ArgumentError getFrustrationInfo(PauliSum([X, Z], 1.0), NaN)
        #> canonical [Z(0.5), X(1.0)]; |c_i·c_j| = 0.5 exactly at edgeThreshold -> excluded
        _, atBound = getFrustrationInfo(PauliSum([X, Z], [1.0, 0.5]), 0.5)
        @test isempty(atBound)
        _, below = getFrustrationInfo(PauliSum([X, Z], [1.0, 0.5]), 0.4)
        @test below == [(1, 2)]

        #> every coeff below threshold -> empty graph (zero survives no strict `> 0`)
        nodes, edges = getFrustrationInfo(PauliSum([X, Z], [0.0, 0.0]))
        @test isempty(nodes) && isempty(edges)
    end

    @testset "complex coefficients (magnitude path)" begin
        #> canonical [Z(1+0im), X(0+1im)]; both |·| = 1 > 0.5 kept; |1·i| = 1 > 0 -> edge
        h = PauliSum([X, Z], [1im, 1.0 + 0im])
        nodes, edges = getFrustrationInfo(curtail(h, 0.5))
        @test nodes == [Z, X]
        @test edges == [(1, 2)]
    end

    @testset "The edge weight is the magnitude of the coefficient product" begin
        #> The product is 2, but multiplying the rounded magnitudes gives nextfloat(2.0)
        h = PauliSum([X, Z], [1.0 + 1.0im, 1.0 - 1.0im])
        @test isempty(last(getFrustrationInfo(h, 2.0)))
        @test last(getFrustrationInfo(h, 2.0; inclusive=true)) == [(1, 2)]
        @test isempty(last(getFrustrationInfo(h, nextfloat(2.0); inclusive=true)))

        #> Squaring the exact product requires wider arithmetic than the inputs.
        m = typemax(Int128)
        h = PauliSum([X, Z], [m, one(m)])
        @test isempty(last(getFrustrationInfo(h, big(m))))
        @test last(getFrustrationInfo(h, big(m); inclusive=true)) == [(1, 2)]
        @test last(getFrustrationInfo(h, big(m) - 1)) == [(1, 2)]

        for T in (Float16, Float32, Float64)
            tiny = floatmin(T)
            for c in ([tiny, tiny], [tiny, zero(T)])
                h = PauliSum([X, Z], c, false)
                @test isempty(last(getFrustrationInfo(h)))
                @test last(getFrustrationInfo(h; inclusive=true)) == [(1, 2)]
                @test isempty(last(getFrustrationInfo(h, tiny)))
            end
        end
    end

    @testset "Rounding at the edge threshold" begin
        #> Both thresholds round to one in T. The original threshold decides the tie.
        for (T, S) in ((Float16, Float32), (Float32, Float64), (Float64, BigFloat))
            h = PauliSum([X, Z], T[2, 0.5])
            below, above = prevfloat(one(S)), nextfloat(one(S))
            @test last(getFrustrationInfo(h, below)) == [(1, 2)]
            @test isempty(last(getFrustrationInfo(h, above; inclusive=true)))
        end

        #> A tiny positive threshold still excludes zero after conversion rounds to zero.
        h = PauliSum([X, Z], Float32[0, 1], false)
        @test isempty(last(getFrustrationInfo(h, nextfloat(0.0); inclusive=true)))

        #> These three distinct coefficients coincide when rounded to Float32.
        for a in (prevfloat(1.0), 1.0, nextfloat(1.0))
            h = PauliSum([X, Z], [a, 1.0])
            @test isempty(last(getFrustrationInfo(h, 1f0))) == (a <= 1)
            @test isempty(last(getFrustrationInfo(h, 1f0; inclusive=true))) == (a < 1)
        end
    end

    @testset "Edge weights outside the range of squared thresholds" begin
        for k in (-400, 400)
            a = ldexp(1.0, k)
            h = PauliSum([X, Z], [complex(a, a), complex(a, -a)])
            weight = ldexp(1.0, 2k + 1)
            @test isempty(last(getFrustrationInfo(h, weight)))
            @test last(getFrustrationInfo(h, weight; inclusive=true)) == [(1, 2)]
            @test last(getFrustrationInfo(h, prevfloat(weight))) == [(1, 2)]
        end
    end

    @testset "The rounded product determines the edge at low precision" begin
        #> The exact product lies between one and the midpoint to its successor.
        for T in (Float16, Float32, Float64)
            x = one(T)
            h = PauliSum([X, Z], [prevfloat(x), nextfloat(x)])
            @test isempty(last(getFrustrationInfo(h, 1)))
            @test last(getFrustrationInfo(h, 1; inclusive=true)) == [(1, 2)]
        end
    end

    @testset "Finite and nonfinite coefficients in the same graph" begin
        for T in (Float16, Float32, Float64)
            h = PauliSum([Z, X, Y], T[1, 2, NaN], false)
            @test last(getFrustrationInfo(h; inclusive=true)) == [(1, 2)]
            @test last(getFrustrationInfo(h, 1)) == [(1, 2)]
            h = PauliSum([Z, X, Y], T[1, 2, Inf], false)
            @test last(getFrustrationInfo(h, 10)) == [(1, 3), (2, 3)]
        end
    end

    @testset "Only anticommuting pairs require a coefficient product" begin
        coeffs = Int8[typemax(Int8), 2]
        @test_throws OverflowError getFrustrationInfo(PauliSum([X, Z], coeffs))
        @test isempty(last(getFrustrationInfo(PauliSum([Id, Z], coeffs))))
    end

    @testset "An overflowing magnitude with a finite product" begin
        for T in (Float16, Float32, Float64)
            m = floatmax(T)
            for c in ([complex(m, m), complex(T(0.25))], [complex(T(0.25)), complex(m, m)])
                h = PauliSum([X, Z], c)
                @test isempty(last(getFrustrationInfo(h, m)))
                @test last(getFrustrationInfo(h, m / T(4))) == [(1, 2)]
            end
        end
    end

    @testset "multi-site commutation feeds the graph (vector path)" begin
        XX = PauliStr([symX, symX])   #> X₁X₂
        ZZ = PauliStr([symZ, symZ])   #> Z₁Z₂ — commutes with XX (two anticommutes cancel)
        YI = PauliStr([symY, symI])   #> Y₁
        _, edges = getFrustrationInfo([XX, ZZ, YI])
        @test edges == [(1, 3), (2, 3)]   #> XX–ZZ commute; both anticommute with Y₁
    end

    @testset "structural invariants" begin
        nodes, edges = getFrustrationInfo([X, Y, Z])
        @test wellFormed(nodes, edges)
        h = PauliSum([Id, X, Z], [0.01, 1.0, 1.0])
        nodes, edges = getFrustrationInfo(curtail(h, 0.5))
        @test wellFormed(nodes, edges)
    end
end

end
