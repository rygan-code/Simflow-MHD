# Scalar slope limiters used in face reconstruction.

@inline function minmod(a, b)
    return ifelse(isnan(a) || isnan(b), a + b, ifelse(a*b > 0, (abs(a) > abs(b)) ? b : a, zero(a)))
end
