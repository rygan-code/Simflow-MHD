# Measure absolute and relative discrete metric closure residuals.

function ct_metric_closure_stats(temp_metrics_h, blocks)
    sum_squared = 0.0
    max_norm = 0.0
    ncell_total = 0
    for (bid, values) in temp_metrics_h
        b = blocks[bid]
        Areai, nxi, nyi, nzi = values[2:5]
        Areaj, nxj, nyj, nzj = values[6:9]
        Areak, nxk, nyk, nzk = values[10:13]
        Vol = values[14]
        for k in 1:b.Nz, j in 1:b.Ny, i in 1:b.Nx
            ii = i + NG
            jj = j + NG
            kk = k + NG
            cx = Vol[ii,jj,kk] * (
                Areai[ii+1,jj,kk]*nxi[ii+1,jj,kk] - Areai[ii,jj,kk]*nxi[ii,jj,kk] +
                Areaj[ii,jj+1,kk]*nxj[ii,jj+1,kk] - Areaj[ii,jj,kk]*nxj[ii,jj,kk] +
                Areak[ii,jj,kk+1]*nxk[ii,jj,kk+1] - Areak[ii,jj,kk]*nxk[ii,jj,kk]
            )
            cy = Vol[ii,jj,kk] * (
                Areai[ii+1,jj,kk]*nyi[ii+1,jj,kk] - Areai[ii,jj,kk]*nyi[ii,jj,kk] +
                Areaj[ii,jj+1,kk]*nyj[ii,jj+1,kk] - Areaj[ii,jj,kk]*nyj[ii,jj,kk] +
                Areak[ii,jj,kk+1]*nyk[ii,jj,kk+1] - Areak[ii,jj,kk]*nyk[ii,jj,kk]
            )
            cz = Vol[ii,jj,kk] * (
                Areai[ii+1,jj,kk]*nzi[ii+1,jj,kk] - Areai[ii,jj,kk]*nzi[ii,jj,kk] +
                Areaj[ii,jj+1,kk]*nzj[ii,jj+1,kk] - Areaj[ii,jj,kk]*nzj[ii,jj,kk] +
                Areak[ii,jj,kk+1]*nzk[ii,jj,kk+1] - Areak[ii,jj,kk]*nzk[ii,jj,kk]
            )
            norm_squared = cx*cx + cy*cy + cz*cz
            sum_squared += norm_squared
            max_norm = max(max_norm, sqrt(norm_squared))
            ncell_total += 1
        end
    end
    return sqrt(sum_squared / max(1, ncell_total)), max_norm
end

function ct_metric_closure_relative_stats(temp_metrics_h, blocks)
    sum_squared = 0.0
    max_relative = 0.0
    ncell_total = 0
    for (bid, values) in temp_metrics_h
        b = blocks[bid]
        Areai, nxi, nyi, nzi = values[2:5]
        Areaj, nxj, nyj, nzj = values[6:9]
        Areak, nxk, nyk, nzk = values[10:13]
        Vol = values[14]
        for k in 1:b.Nz, j in 1:b.Ny, i in 1:b.Nx
            ii = i + NG
            jj = j + NG
            kk = k + NG
            sx = (
                Areai[ii+1,jj,kk]*nxi[ii+1,jj,kk] - Areai[ii,jj,kk]*nxi[ii,jj,kk] +
                Areaj[ii,jj+1,kk]*nxj[ii,jj+1,kk] - Areaj[ii,jj,kk]*nxj[ii,jj,kk] +
                Areak[ii,jj,kk+1]*nxk[ii,jj,kk+1] - Areak[ii,jj,kk]*nxk[ii,jj,kk]
            )
            sy = (
                Areai[ii+1,jj,kk]*nyi[ii+1,jj,kk] - Areai[ii,jj,kk]*nyi[ii,jj,kk] +
                Areaj[ii,jj+1,kk]*nyj[ii,jj+1,kk] - Areaj[ii,jj,kk]*nyj[ii,jj,kk] +
                Areak[ii,jj,kk+1]*nyk[ii,jj,kk+1] - Areak[ii,jj,kk]*nyk[ii,jj,kk]
            )
            sz = (
                Areai[ii+1,jj,kk]*nzi[ii+1,jj,kk] - Areai[ii,jj,kk]*nzi[ii,jj,kk] +
                Areaj[ii,jj+1,kk]*nzj[ii,jj+1,kk] - Areaj[ii,jj,kk]*nzj[ii,jj,kk] +
                Areak[ii,jj,kk+1]*nzk[ii,jj,kk+1] - Areak[ii,jj,kk]*nzk[ii,jj,kk]
            )
            residual = sqrt(sx^2 + sy^2 + sz^2) * Vol[ii,jj,kk]
            scale = Vol[ii,jj,kk] * (
                Areai[ii+1,jj,kk] + Areai[ii,jj,kk] +
                Areaj[ii,jj+1,kk] + Areaj[ii,jj,kk] +
                Areak[ii,jj,kk+1] + Areak[ii,jj,kk]
            )
            relative = residual / max(scale, eps(Float64))
            sum_squared += relative^2
            max_relative = max(max_relative, relative)
            ncell_total += 1
        end
    end
    return sqrt(sum_squared / max(1, ncell_total)), max_relative
end
