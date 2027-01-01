#include <stdio.h>
#include <stdint.h>
#include "agirlik.h"
#include "ornek.h"


float conv_nokta(int kanal, int n, float bias, const float *g, const float *w, int r, int s)
{
    float toplam = bias;
    for(int k = 0; k<kanal; k++){
        for (int y = -1; y <= 1; y++)
        {
            for (int x = -1; x <= 1; x++)
            {
                int R = r + y;

                int S = s + x;

                if (R < 0 || S < 0 || R >= n || S >= n)
                    continue;

                float piksel = g[k * n * n + R * n + S];
                float sayi   = w[k * 9 + (y + 1) * 3 + (x + 1)];
                toplam = toplam + piksel * sayi;
            }
        }
    }
    return toplam;
}

static float sonuc[16][14][14];
static float sonuc2[32][7][7];
static float puan[10];
void genel(const float *g)
{
    for(int8_t paralel = 0; paralel <16; paralel++)
    {
        for(int8_t satir = 0; satir < 14; satir++)
        {
            for(int8_t sutun = 0; sutun < 14; sutun++)
            {
                float en_buyuk = 0;
                for (int i = 0; i < 2; i++)
                {
                    for (int j = 0; j < 2; j++)
                    {
                        float v = conv_nokta(1, 28, conv1_b[paralel], g, &conv1_w[paralel][0][0][0], satir * 2 + i, sutun * 2 + j);

                        if (v > en_buyuk)
                        en_buyuk = v;
                    }
                }
                sonuc[paralel][satir][sutun] = en_buyuk;
            }
        }
    }
}
void genel2(const float *g)
{
    for(int8_t paralel = 0; paralel <32; paralel++)
    {
        for(int8_t satir = 0; satir < 7; satir++)
        {
            for(int8_t sutun = 0; sutun <7; sutun++)
            {
                float en_buyuk = 0;
                for (int i = 0; i < 2; i++)
                {
                    for (int j = 0; j < 2; j++)
                    {
                        float v = conv_nokta(16, 14, conv2_b[paralel], g, &conv2_w[paralel][0][0][0], satir * 2 + i, sutun * 2 + j);

                        if (v > en_buyuk)
                        en_buyuk = v;
                    }
                }
                sonuc2[paralel][satir][sutun] = en_buyuk;
            }
        }
    }
}
int linear(const float *b)
{
    for (int sinif = 0; sinif < 10; sinif++)
    {
        float toplam = lin_b[sinif];
        for (int j = 0; j < 1568; j++)
        {
            toplam = toplam + b[j] * lin_w[sinif][j];
        }
        puan[sinif] = toplam;
    }

    int en_iyi = 0;
    for (int sinif = 1; sinif < 10; sinif++)
    {
        if (puan[sinif] > puan[en_iyi])
            en_iyi = sinif;
    }
    return en_iyi;
}
int main(void)
{
    static float g[784];

    for (int i = 0; i < 784; i++)
        g[i] = ornek_resim[i] / 255.0f;

    genel(g);
    genel2(&sonuc[0][0][0]);
    int cevap = linear(&sonuc2[0][0][0]);

    for (int i = 0; i < 10; i++)
        printf("%d  C: %f  PyTorch: %f\n", i, puan[i], ornek_puan[i]);
    printf("Cevap: %d\n", cevap);
    return 0;
}
